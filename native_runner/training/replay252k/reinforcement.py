"""终局回报加权回归与原生训练场双侧同策略 PPO。"""

from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from native_runner.contracts import ActionKind, ActionV1, ObservationTier, TargetKind
from native_runner.match_factory import NATIVE_FINALIZATION_DEADLINE_TICK, NATIVE_GAMEPLAY_END_TICK, MatchConfig
from native_runner.royaleapi_replay import resolve_native_card

from .hog26 import DECK
from .model import D, cuts
from .training_core import ops

LEGACY_RECIPE = dict(version=1, results_sha256="11867d786cbe65d7fcb18fc59e20912e92e07a9c47d6ee41ba959df09fb0e142",
                     awr_weight=.1, value_weight=.1, gamma=.9997, gae_lambda=.95, clip=.2,
                     passes=2, batch=64, actor_lr=1e-6, critic_lr=1e-4, target_kl=.02, shaping_beta=.05)
V2_RECIPE = dict(LEGACY_RECIPE, version=2, mc_mix=.1, drift_guard="all_and_play")
RECIPE = dict(V2_RECIPE, version=3, shaping_beta=0.)
RECIPES = (RECIPE, V2_RECIPE, LEGACY_RECIPE)


def outcomes(path, tags, train, device):
    import pyarrow.dataset as ds

    table = ds.dataset(path, format="parquet").to_table(columns=["replay_tag", "result"])
    mapping = dict(zip(*(column.to_pylist() for column in table.columns), strict=True))
    if len(mapping) != len(table) or len(mapping) != len(tags):
        raise ValueError("回放终局编号重复或缺失")
    codes = {"victory": 1, "defeat": -1, "draw": 0}
    values = np.array([codes[mapping[t]] for t in tags], dtype=np.int8)
    if hashlib.sha256(values.tobytes()).hexdigest() != RECIPE["results_sha256"]:
        raise ValueError("回放终局与固定缓存不符")
    # 仅训练分区可取奖励，越界取用会触发非有限损失保护。
    result = torch.full((len(tags),), float("nan"), device=device)
    result[train] = torch.as_tensor(values[train], device=device, dtype=torch.float32)
    return result


class Heads(nn.Module):
    """训练用价值头及自博弈出牌门。移动端使用同一出牌门。"""

    def __init__(self):
        super().__init__()
        self.value = nn.Linear(D, 1)
        self.gate = nn.Linear(D + 1, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)


class OfflineCritic(nn.Module):
    """单独预测回放第二方的终局回报。PPO 的折扣回报与此任务分开拟合。"""

    def __init__(self):
        super().__init__()
        self.value = nn.Linear(D, 1)
        self.residual = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 1))
        for layer in (self.value, self.residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, hidden):
        return (self.value(hidden) + self.residual(hidden)).float().tanh().squeeze(-1)


def offline_critic(state):
    from .volume import REPLAY_RECIPE

    with torch.random.fork_rng(devices=[]):
        critic = OfflineCritic()
    if state and ("offline_critic" in state or "replay_recipe" in state):
        if state.get("replay_recipe") != REPLAY_RECIPE or "offline_critic" not in state:
            raise ValueError("回放价值头或配方缺失")
        critic.load_state_dict(state["offline_critic"])
        if not all(torch.isfinite(p).all() for p in critic.parameters()):
            raise ValueError("回放价值头参数异常")
    return critic


def offline_loss(heads, hidden, outputs, target, team_result, selected=None):
    """第二方的蒙特卡洛价值，按实际行动方的优势加权选牌及落点。"""
    return ops().offline_loss(dict(heads.named_parameters()), hidden, outputs[1], outputs[3], target, team_result,
                              selected, RECIPE["awr_weight"], RECIPE["value_weight"])


def environment(workdir, *, stack):
    from fl_royale.training import environment as local_environment
    from native_runner.training.v4.ppo_runtime import ppo_environment_config_v4
    from . import arena_runtime, x86_arena

    native, identity, check = stack.enter_context(x86_arena.independent(workdir, arena_runtime.baseline()))
    config = ppo_environment_config_v4(gamma_per_decision=RECIPE["gamma"], shaping_beta=RECIPE["shaping_beta"])
    arena = local_environment(native, config)
    arena.check_reference = check
    arena.training_identity = identity
    return arena, identity["sha256"]


def observe(history, seen, obs, vocab):
    """只记公开且已执行的普通出牌，第二方视角，敌方坐标恒缺失。"""
    if obs.tier != ObservationTier.FAIR or obs.owner not in (0, 1):
        raise ValueError("自博弈需要公平观测")
    for event in sorted(obs.events, key=lambda e: e.tick):
        if event.event_type != "action_executed" or event.card_id is None:
            continue
        key = (event.tick, event.owner, event.card_id)
        if key in seen:
            continue
        if event.owner not in (0, 1) or not history[-1][-1] <= event.tick <= obs.tick:
            raise ValueError("自博弈事件归属或时序异常")
        seen.add(key)
        own = event.owner == obs.owner
        cell = 0
        if own and event.position is not None:
            x, y = (int(v // 1000) for v in event.position)
            if not (0 <= x < 18 and 0 <= y < 32):
                raise ValueError("自博弈事件位置越界")
            cell = 1 + x + 18 * y
            if obs.owner == 0:
                cell = 577 - cell
        if len(history) >= 288 or event.tick > NATIVE_GAMEPLAY_END_TICK:
            raise ValueError("超出移动端历史范围")
        history.append((vocab[event.card_id], 2 if own else 1, cell, event.tick // 20,
                        bisect_left(cuts, event.tick - history[-1][-1]), len(history), event.tick))


@dataclass
class Decision:
    history: tuple
    cards: tuple
    elixir: float
    card: int = 0
    cell: int = 0
    legal: tuple = ()
    old_logp: float = 0.
    value: float = 0.
    reward: float = 0.
    duration: float = 0.
    advantage: float = 0.


def _encode_rows(model, rows):
    device = next(model.parameters()).device
    lengths = [len(row.history) for row in rows]
    width = max(lengths)
    history = torch.tensor([list(row.history) + [(0,) * 7] * (width - len(row.history))
                            for row in rows], dtype=torch.long, device=device)[..., :6]
    return ops().policy(history, torch.tensor(lengths, device=device), dict(model.named_parameters()))


class Actor:
    """固定参数地址，按实际长度复用前向图。每次推理都重新读取本局历史。"""

    def __init__(self, model, heads):
        if hasattr(heads, "tactics"):
            raise ValueError("局势策略需要原生并行战场观测")
        self.model, self.heads = model, heads
        self.weights = dict(model.named_parameters())
        self.device = next(model.parameters()).device
        self.graphs = {}
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    @classmethod
    def ppo(cls, model, heads):
        return cls(deepcopy(model).requires_grad_(False).double().eval(),
                   deepcopy(heads).requires_grad_(False).double().eval())

    def refresh(self, model, heads):
        # 默认原位拷贝，已捕获的图继续引用同一份存储。
        self.model.load_state_dict(model.state_dict())
        self.heads.load_state_dict(heads.state_dict())

    def encode(self, history):
        size = len(history)
        if self.stream is None:
            raise ValueError("仅 CUDA 采集使用前向图")
        if size not in self.graphs:
            buf = torch.empty((1, size, 7), dtype=torch.long, device=self.device)
            lengths = torch.tensor([size], device=self.device)
            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                graph.capture_begin()
                try:
                    outputs = ops().policy(buf[..., :6], lengths, self.weights)
                finally:
                    graph.capture_end()
            current.wait_stream(self.stream)
            self.graphs[size] = graph, buf, lengths, outputs
        graph, buf, _, outputs = self.graphs[size]
        buf.copy_(torch.tensor([history], dtype=torch.long), non_blocking=True)
        graph.replay()
        # 两侧可能共用同长度的图，不能让另一侧的重放覆盖本侧缓存。
        return tuple(x.clone() if x is not None else None for x in outputs)


class _GateGraph:
    """局内固定的模型和阵营共用一张采样图。每拍刷新合法牌、圣水和编码。"""

    def __init__(self, heads, logits, hidden):
        self.heads = heads
        self.logits = logits.clone()
        self.hidden = hidden.clone()
        # 只传一次主机输入。上次输出已同步，主机可安全复用固定内存。
        self.host = torch.empty((1, logits.size(1) + 1), dtype=hidden.dtype, pin_memory=True)
        self.inputs = torch.empty_like(self.host, device=hidden.device)
        self.array = self.host.numpy()[0]
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=hidden.device)
        stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(stream):
            # 首拍先走普通路径预热，捕获只记录操作，不抽取额外随机数。
            self.graph.capture_begin()
            try:
                masked = self.logits.masked_fill(self.inputs[:, 1:] == 0, -torch.inf)
                scores, value = ops().gate_value(masked, self.hidden, self.inputs[:, :1], dict(heads.named_parameters()))
                dist = Categorical(logits=scores, validate_args=False)
                self.card = dist.sample()
                logp = dist.logits.gather(1, self.card[:, None])
                self.output = torch.stack((self.card[0], value[0], logp[0, 0]))
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(hidden.device).wait_stream(stream)

    def draw(self, logits, hidden, row):
        self.array.fill(0)
        self.array[1:][list(row.cards)] = 1
        self.array[0] = row.elixir / 10
        self.inputs.copy_(self.host, non_blocking=True)
        self.logits.copy_(logits)
        self.hidden.copy_(hidden)
        self.graph.replay()
        card, value, logp = self.output.tolist()
        return self.card, int(card), value, logp


@dataclass
class _DecisionCache:
    """每局每个阵营独占。局内策略固定，仅复用不依赖当前手牌和圣水的结果。"""
    history: tuple = ()
    encoded: tuple | None = None
    gate: _GateGraph | None = None
    warmed: bool = False
    actor: Actor | None = None

    def lookup(self, model, row):
        if self.encoded is None or self.history != row.history:
            if self.actor is not None and self.warmed:
                self.encoded = self.actor.encode(row.history)
            else:
                self.encoded = _encode_rows(model, [row])
            self.history = row.history
        return self.encoded


def policy_features(model, rows, *, cache=None):
    if cache is None:
        card, h, u, cells = _encode_rows(model, rows)
    else:
        if torch.is_grad_enabled() or len(rows) != 1:
            raise ValueError("历史缓存仅供单侧采集使用")
        card, h, u, cells = cache.lookup(model, rows[0])
    # 一次传入整批合法牌，避免在设备上逐行发起索引写入。
    mask = np.zeros(card.shape, dtype=bool)
    for i, row in enumerate(rows):
        mask[i, row.cards] = True
    return card.masked_fill(~torch.as_tensor(mask, device=card.device), -torch.inf), h, u, cells


def features(model, heads, rows, *, cache=None):
    if hasattr(heads, "tactics"):
        raise ValueError("缺少局势策略的原生战场输入")
    card, h, u, previous = policy_features(model, rows, cache=cache)
    elixir = h.new_tensor([[row.elixir / 10] for row in rows])
    logits, value = ops().gate_value(card, h, elixir, dict(heads.named_parameters()))
    return Categorical(logits=logits, validate_args=False), value, u, previous


def placement_weights(model):
    weights = {"c.weight": model.c.weight, **dict(model.other.named_parameters(prefix="other"))}
    if model.placement is not None:
        weights.update(model.placement.named_parameters(prefix="placement"))
    return weights


def placement(model, u, previous, cards, allowed):
    return Categorical(logits=ops().placement(u, previous, cards, allowed, placement_weights(model)), validate_args=False)


@torch.no_grad()
def decide(model, heads, obs, history, vocab, ticks, *, cache=None):
    options = {}
    for slot, active in enumerate(obs.action_mask.hand_slots):
        if not active:
            continue
        entry = obs.action_mask.placement_masks[str(slot)]
        allowed = entry["row_major"]
        if len(allowed) != 32 or any(len(line) != 18 for line in allowed):
            raise ValueError("落点掩码维度不符")
        if any(map(any, allowed)):
            card = vocab[entry["visible_card_id"]]
            if card in options:
                raise ValueError("速猪手牌重复")
            options[card] = slot, allowed
    wait = ActionV1.wait(obs.owner, ticks=ticks)
    if not options:
        return wait, None
    row = Decision(tuple(history), tuple(options), float(obs.action_mask.reasons["effective_elixir"]))
    if cache is not None and cache.warmed:
        logits, hidden, u, previous = cache.lookup(model, row)
        if cache.gate is None or cache.gate.heads is not heads:
            cache.gate = _GateGraph(heads, logits, hidden)
        card, row.card, row.value, row.old_logp = cache.gate.draw(logits, hidden, row)
    else:
        dist, value, u, previous = features(model, heads, [row], cache=cache)
        card = dist.sample()
        logp = dist.logits.gather(1, card[:, None])
        row.card, row.value, row.old_logp = card.item(), value.item(), logp.item()
        if cache is not None:
            cache.warmed = u.is_cuda
    if not math.isfinite(row.old_logp) or not math.isfinite(row.value):
        raise ValueError("采样概率或价值异常")
    if not row.card:
        return wait, row
    slot, allowed = options[row.card]
    row.legal = tuple(bool(x) for line in allowed for x in line)
    if obs.owner == 0:
        row.legal = row.legal[::-1]
    grid = placement(model, u, previous, card, torch.tensor([row.legal], device=u.device))
    cell = grid.sample()
    cell_logp = grid.logits.gather(1, cell[:, None])
    row.cell = cell.item()
    row.old_logp += cell_logp.item()
    if not math.isfinite(row.old_logp) or not row.legal[row.cell]:
        raise ValueError("采样落点或概率异常")
    world = 575 - row.cell if obs.owner == 0 else row.cell
    return ActionV1(owner=obs.owner, kind=ActionKind.PLAY_CARD, hand_slot=slot, target_kind=TargetKind.GRID,
                    target_grid=(world % 18, world // 18), next_decision_ticks=ticks), row


def finish(lane):
    if not any(row.card for row in lane):
        raise ValueError("自博弈缺少出牌决策")
    advantages = ops().advantages(
        [row.reward for row in lane], [row.value for row in lane], [row.duration for row in lane],
        RECIPE["gamma"], RECIPE["gae_lambda"], RECIPE["mc_mix"],
    )
    for row, advantage in zip(lane, advantages, strict=True):
        row.advantage = advantage


def verified_result(env, runtime):
    if not getattr(env.native, "offline_selfplay", False):
        return env.native.verify_training_result() == runtime
    from native_runner.contracts import content_hash

    record = dict(env.training_identity)
    digest = record.pop("sha256")
    # 受信任工厂封装器在调用前后核对身份，底层必须明确返回 True。
    return (record["mode"] == "fl16-offline" and digest == runtime == content_hash(record)
            and record["backend"] == env.native.identity and env.native.verify_training_result() is None)


def collect(env, model, heads, vocab, match, runtime, *, players=None, actors=None):
    from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK

    offline = getattr(env.native, "offline_selfplay", False)
    if offline:
        match = env.native.prepare_training_match(match)
    obs, _ = env.reset(match_config=match, options=dict(render_mode="headless", decision_ticks=1,
                        event_driven_decisions=False, allow_initial_remaining_runtime_rejections=True))
    policies = players if players is not None else ((model, heads), (model, heads))
    if actors is None:
        actors = (None, None)
    caches = [_DecisionCache(actor=a) for a in actors]
    for actor, (policy, modules) in zip(actors, policies, strict=True):
        if actor is not None and (actor.model is not policy or actor.heads is not modules):
            raise ValueError("采样图与行动方权重不符")
    histories = [[(0,) * 7] for _ in range(2)]
    seen = [set(), set()]
    lanes = [[], []]
    requests = [{}, {}]
    executed = [{}, {}]
    for _ in range(NATIVE_FINALIZATION_DEADLINE_TICK):
        tick = obs[0].tick
        ticks = 1
        commands = {}
        for owner in (0, 1):
            if obs[owner].tick != tick or obs[owner].owner != owner:
                raise ValueError("双侧观测不同步")
            observe(histories[owner], seen[owner], obs[owner], vocab)
            commands[owner] = ActionV1.wait(owner, ticks=ticks)
            # 加时截止后仅等待原生判胜。等待期间的折扣和奖励仍累加到末次决策。
            if FIRST_POLICY_DECISION_TICK <= tick < NATIVE_GAMEPLAY_END_TICK:
                commands[owner], row = decide(
                    *policies[owner], obs[owner], histories[owner], vocab, ticks, cache=caches[owner]
                )
                if row is not None:
                    lanes[owner].append(row)
                    if (offline or players is not None) and row.card:
                        requests[owner][tick] = row
        obs, rewards, terms, truncs, _ = env.step(commands, record_trace=False, policy_features_only=True,
                                                deployment_events_only=True)
        if (truncs["__all__"] or any(o.truncated for o in obs.values())
                or obs[0].tick != tick + 1 or obs[0].tick != obs[1].tick):
            raise ValueError("自博弈被截断或原生拍不连续")
        if not math.isclose(float(rewards[0]) + float(rewards[1]), 0., abs_tol=1e-6):
            raise ValueError("双侧奖励不符合零和约束")
        for owner, lane in enumerate(lanes):
            if lane:
                last = lane[-1]
                last.reward += RECIPE["gamma"] ** last.duration * float(rewards[owner])
                last.duration += (obs[0].tick - tick) / 5
        if offline or players is not None:
            for owner in (0, 1):
                for event in obs[owner].events:
                    if event.event_type != "action_executed" or event.owner != owner or event.card_id is None:
                        continue
                    requested = event.data.get("requested_tick")
                    row = requests[owner].get(requested)
                    if row is None or row.card != vocab[event.card_id] or event.position is None:
                        raise ValueError("原生出牌无法绑定到原始决策")
                    x, y = (int(v // 1000) for v in event.position)
                    if not (0 <= x < 18 and 0 <= y < 32) or x + y * 18 != (row.cell if owner else 575 - row.cell):
                        raise ValueError("原生出牌落点与决策不一致")
                    executed[owner][requested] = row
        if terms["__all__"]:
            terminal = obs[0].terminal
            for owner in (0, 1):
                observe(histories[owner], seen[owner], obs[owner], vocab)
            if (not terminal.ended or obs[1].terminal != terminal or terminal.terminal_tick != obs[0].tick
                    or terminal.reason == "draw_or_unexposed_tiebreak"
                    or not verified_result(env, runtime)):
                raise ValueError("自博弈终局证据或环境不符")
            if seen[0] != seen[1] or {k[1] for k in seen[0]} != {0, 1}:
                raise ValueError("双侧已执行出牌证据不完整")
            for lane in lanes:
                finish(lane)
            game = dict(seed=match.seed, decision_ticks=1, ticks=obs[0].tick, reason=terminal.reason,
                        result=list(terminal.result_by_owner), executed=len(seen[0]))
            if offline:
                if any(sent.keys() != confirmed.keys() for sent, confirmed in zip(requests, executed, strict=True)):
                    raise ValueError("存在未核实执行的出牌，拒绝将请求计入学习")
                evidence = env.native.training_evidence
                if evidence["seed"] != match.seed or evidence["terminal_tick"] != game["ticks"]:
                    raise ValueError("训练桥终局与对局记录不同")
                from .arena_runtime import archive_trace

                game["native"] = archive_trace(evidence, env.native.identity)
            if players is not None:
                if sum(map(len, executed)) != len(seen[0]):
                    raise ValueError("双模型出牌核验数量不符")
                return [list(side.values()) for side in executed], game
            return lanes[0] + lanes[1], game
    raise ValueError("自博弈未到终局")


class RolloutBatch:
    """只缓存输入和前缀关系。每步用当前参数重新编码，按原行序计算全部决策损失。"""

    def __init__(self, model, rows):
        self.device = next(model.parameters()).device
        self.lengths = np.array([len(r.history) for r in rows], dtype=np.int64)
        self.played = np.array([bool(r.card) for r in rows])
        # 等待期间的相同历史只打包一次，手牌、圣水和落点合法性始终逐行保存。
        unique = {}
        indices = [unique.setdefault(r.history, len(unique)) for r in rows]
        self.unique = unique
        self.history_ids = indices
        self.chains = None
        history = np.zeros((len(unique), self.lengths.max(), 7), dtype=np.int64)
        for events, i in unique.items():
            history[i, :len(events)] = events
        self.history = torch.as_tensor(history, device=self.device)
        self.indices = torch.tensor(indices, device=self.device)
        self.sizes = torch.as_tensor(self.lengths, device=self.device)
        masks = np.zeros((len(rows), 124), dtype=bool)
        legal = np.zeros((len(rows), 576), dtype=bool)
        for i, row in enumerate(rows):
            masks[i, row.cards] = True
            if row.card:
                if len(row.legal) != 576:
                    raise ValueError("已出牌决策的落点掩码不完整")
                legal[i] = row.legal
        self.blocked = torch.as_tensor(~masks, device=self.device)
        self.legal = torch.as_tensor(legal, device=self.device)
        self.cards = torch.tensor([r.card for r in rows], device=self.device)
        self.cells = torch.tensor([r.cell for r in rows], device=self.device)
        self.elixir = torch.tensor([[r.elixir / 10] for r in rows], device=self.device, dtype=torch.float64)

    def minibatches(self, size, rng=None):
        """每遍只传一次顺序，主机按同一切片确定批宽和实际出牌行。"""
        count = len(self.lengths)
        order = np.arange(count) if rng is None else rng.permutation(count)
        device_order = torch.as_tensor(order, device=self.device)
        for start in range(0, count, size):
            yield order[start:start + size], device_order[start:start + size]

    def _prefix_chains(self):
        # 仅完整相等的历史前缀可共用因果编码，分叉后的两条轨迹各自独立。
        chains = {}
        for events in sorted(self.unique, key=len, reverse=True):
            if events not in chains:
                for end in range(len(events), 0, -1):
                    prefix = events[:end]
                    if prefix in chains:
                        break
                    chains[prefix] = self.unique[events]
        return np.array([chains[h] for h in self.unique], dtype=np.int64)[self.history_ids]

    def _prefix_map(self, ids):
        if self.chains is None:
            self.chains = self._prefix_chains()
        # 每条链只选本批最长的一行，其他局、其他批以及未来标签均不参与编码。
        groups, inverse = np.unique(self.chains[ids], return_inverse=True)
        inverse = inverse.reshape(-1)
        if len(groups) == len(ids):
            return None
        lengths = self.lengths[ids]
        longest = np.zeros(len(groups), dtype=np.int64)
        np.maximum.at(longest, inverse, lengths)
        rows = np.flatnonzero(lengths == longest[inverse])
        representatives = np.empty(len(groups), dtype=np.int64)
        representatives[inverse[rows]] = rows
        mapping = torch.as_tensor(np.concatenate((representatives, inverse)), device=self.device)
        return mapping[:len(groups)], mapping[len(groups):]

    def policy(self, model, ids, index, *, weights=None, share=False):
        width = int(self.lengths[ids].max())
        history = self.history[self.indices[index], :width, :6]
        if weights is None:
            weights = dict(model.named_parameters())
        mapping = self._prefix_map(ids) if share else None
        if mapping is None:
            logits, h, u, previous = ops().policy(history, self.sizes[index], weights)
        else:
            logits, h, u, previous = ops().prefix_policy(history, self.sizes[index], *mapping, weights)
        return logits.masked_fill(self.blocked[index], -torch.inf), h, u, previous

    def score(self, model, heads, ids, index, *, double=False):
        if hasattr(heads, "tactics"):
            raise ValueError("局势策略需要逐拍战场重打分")
        # 单条采集和变长批次的矩阵归约顺序不同。PPO 全程双精度前向，
        # 每步从最新主参数可微转换，梯度和优化器状态仍归属原参数。
        weights = dict(model.named_parameters())
        aux = dict(heads.named_parameters())
        if double:
            weights = {k: v.double() for k, v in weights.items()}
            aux = {k: v.double() for k, v in aux.items()}
        logits, h, u, previous = self.policy(model, ids, index, weights=weights, share=double or RECIPE.get("shared_fp32", False))
        played = torch.as_tensor(np.flatnonzero(self.played[ids]), device=self.device)
        placed = index[played]
        return ops().action_score(logits, h, u, previous, self.elixir[index].to(h.dtype), self.cards[index], played,
                                  self.cells[placed], self.legal[placed], aux, weights)


def score(model, heads, rows):
    batch = RolloutBatch(model, rows)
    return batch.score(model, heads, *next(batch.minibatches(len(rows))))


def optimize(model, heads, optimizer, old, values, advantage, played, batches, *, accumulate=False, policy_weight=None):
    """串行和并行共用一次行为复核与更新规则。每次遍历都用最新权重重新打分。"""
    returns = advantage + values
    std = advantage.std(unbiased=False)
    if not torch.isfinite(returns).all() or not torch.isfinite(std) or std < 1e-8:
        raise ValueError("自博弈优势无效")
    normalized = (advantage - advantage.mean()) / std
    if policy_weight is not None:
        if policy_weight.shape != normalized.shape or not torch.isfinite(policy_weight).all() or (policy_weight <= 0).any():
            raise ValueError("破塔后策略样本权重无效")
        # 正权重作用于裁剪策略项；价值回报、行为复核和 KL 闸均不变。
        normalized = normalized * (policy_weight / policy_weight.mean())
    with torch.no_grad():
        checked = 0
        fp32_tail_rows = []
        fp32_tail_max = []
        for index, logp, value in batches(False):
            reference = old[index]
            if accumulate:
                # CUDA graph inference and minibatch rescoring use different
                # fp32 reduction widths. Keep a hard per-row guard and bound
                # the number of rows outside the ordinary tolerance.
                torch.testing.assert_close(logp, reference, atol=2e-4, rtol=1e-5)
                delta = (logp - reference).abs()
                tail = ~torch.isclose(logp, reference, atol=1e-4, rtol=1e-5)
                fp32_tail_rows.append(tail.sum())
                fp32_tail_max.append(delta.max())
            else:
                torch.testing.assert_close(logp, reference, atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(value, values[index], atol=1e-4, rtol=1e-5)
            checked += logp.numel()
        if checked != old.numel() or not torch.isfinite(old).all() or not played.any():
            raise ValueError("行为策略记录不完整")
        if fp32_tail_rows:
            count = int(torch.stack(fp32_tail_rows).sum())
            if count > max(1, checked // 2000):
                raise ValueError(f"行为概率复核：fp32 误差超限记录过多（{count}/{checked}）")
            if count:
                print(f"行为概率复核：fp32 稀少尾差 {count}/{checked}，最大 {float(torch.stack(fp32_tail_max).max()):.8g}", flush=True)

    parameters = [*model.parameters(), *heads.parameters()]
    steps = scored = clipped = 0
    total_loss = peak_kl = peak_play = peak_wait = peak_grad = 0.
    stopped = False
    def commit():
        norm = nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        return norm.item()

    for _ in range(RECIPE["passes"]):
        if accumulate:
            optimizer.zero_grad(set_to_none=True)
            pass_loss = pass_scored = pass_clipped = 0
        for index, logp, value, *groups in batches(True):
            if groups and (not accumulate or len(groups) != 1 or min(groups[0]) <= 0 or sum(groups[0]) != len(logp)):
                raise ValueError("PPO 合并前向的原始分组无效")
            sizes = groups[0] if groups else [len(logp)]
            losses, metrics = [], []
            for part, scores, estimates in zip(index.split(sizes) if groups else [index], logp.split(sizes),
                                               value.split(sizes), strict=True):
                loss, divergence = ops().ppo_loss(scores, estimates, old[part], normalized[part], returns[part],
                                                  RECIPE["clip"])
                losses.append(loss)
                with torch.no_grad():
                    # 每个原始分组单独检查出牌与等待偏移，禁止用合并均值掩盖局部异常。
                    diff = (scores - old[part]).double()
                    relative = diff.expm1()
                    drift = relative - diff
                    mask = played[part]
                    play_count = mask.sum()
                    play = (drift * mask).sum() / play_count.clamp_min(1)
                    wait = (drift * ~mask).sum() / (mask.numel() - play_count).clamp_min(1)
                    fraction = (relative.abs() > RECIPE["clip"]).sum()
                    metrics.append(torch.stack((loss, divergence, play, wait, fraction)))
            for size, (cost, kl, play, wait, count) in zip(sizes, torch.stack(metrics).tolist(), strict=True):
                if not all(map(math.isfinite, (cost, kl, play, wait))):
                    raise ValueError("PPO 损失或策略偏移异常")
                peak_kl, peak_play, peak_wait = max(peak_kl, kl), max(peak_play, play), max(peak_wait, wait)
                if max(kl, play) > RECIPE["target_kl"]:
                    if not steps:
                        raise ValueError("采样策略与训练策略不一致")
                    stopped = True
                    break
                if accumulate:
                    pass_loss += cost * size
                    pass_scored += size
                    pass_clipped += int(count)
            if stopped:
                break
            if accumulate:
                # 按原始组决策数加权，只遍历一次共享计算图，整遍结束才提交。
                sum(x * (n / old.numel()) for x, n in zip(losses, sizes, strict=True)).backward()
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                peak_grad = max(peak_grad, commit())
                steps += 1
                total_loss += cost * logp.numel()
                scored += logp.numel()
                clipped += int(count)
        if stopped:
            optimizer.zero_grad(set_to_none=True)
            break
        if accumulate:
            if pass_scored != old.numel():
                raise ValueError("并发 PPO 梯度未覆盖整批决策")
            peak_grad = max(peak_grad, commit())
            steps += 1
            total_loss += pass_loss
            scored += pass_scored
            clipped += pass_clipped
    if not steps or not peak_grad or (not stopped and scored != old.numel() * RECIPE["passes"]):
        raise ValueError("PPO 有效更新不足")
    return dict(steps=steps, kl=peak_kl, loss=total_loss / scored, early_stop=stopped,
                quality=dict(plays=int(played.sum()), scored=scored, clipped=clipped,
                             max_play_drift=peak_play, max_wait_drift=peak_wait,
                             max_gradient_norm=peak_grad, advantage_std=std.item()))


def update(model, heads, optimizer, rows, rng, *, double=False):
    batch = RolloutBatch(model, rows)
    old, adv, values = torch.tensor([(r.old_logp, r.advantage, r.value) for r in rows], device=batch.device,
                                    dtype=torch.float64 if double else next(model.parameters()).dtype).T

    def batches(training):
        size = 1024 if double and not training else RECIPE["batch"]
        for ids, index in batch.minibatches(size, rng if training else None):
            yield index, *batch.score(model, heads, ids, index, double=double)

    return optimize(model, heads, optimizer, old, values, adv, torch.as_tensor(batch.played, device=batch.device), batches)


def validate(record):
    data = record.get("reinforcement", {})
    games = data.get("games", [])
    identity = data.get("runtime", "")
    if (data.get("recipe") not in RECIPES or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity)
            or not games or len(games) != data.get("matches") or len({g["seed"] for g in games}) != len(games)
            or any(not g.get("reason") or g["reason"] == "draw_or_unexposed_tiebreak"
                   or g["ticks"] <= 0 or g["executed"] < 2 or g["result"] not in ([-1, 1], [1, -1], [0, 0])
                   for g in games)
            or data.get("decisions", 0) < 2 * len(games) or data.get("steps", 0) < 1
            or data.get("offline_plays", 0) < 1
            or not all(math.isfinite(data.get(k, math.nan)) for k in ("awr", "value_mse", "kl", "loss"))):
        raise ValueError("强化学习监督、终局或 PPO 更新记录不完整")


def restore(state, *, audit=False):
    if state and not audit:
        from . import neural
        neural.require_learned(state)
    heads = Heads()
    if state and any(k in state for k in ("rl_heads", "rl_recipe")):
        if state.get("rl_recipe") not in RECIPES or "rl_heads" not in state:
            raise ValueError("强化学习配方不符")
        if "hog26_tactics" in state:
            from . import tactics
            tactics.verify(state, state["metrics"])
            from . import neural
            cfg = state["hog26_tactics"]
            heads.tactics = (neural.NeuralTactics(towers=cfg.get("towers", False), sequence=cfg.get("sequence", False),
                                                 champion="champion" in cfg or "direct_parent" in cfg)
                             if cfg["recipe"] == neural.RECIPE else tactics.HistoricalWeights())
            if isinstance(heads.tactics, neural.NeuralTactics) and "direct_parent" not in cfg:
                heads.tactics.freeze_scout()
        if "skill_version" in state:
            from .skills import EXPANSION, Forms, VERSION
            if state["skill_version"] != VERSION or not hasattr(heads, "tactics"):
                raise ValueError("技能权重版本或模型不符")
            if "policy_expansion" in state and state["policy_expansion"] != EXPANSION:
                raise ValueError("无法识别策略扩容版本")
            heads.forms = Forms(expanded="policy_expansion" in state)
        heads.load_state_dict(state["rl_heads"])
        if not all(torch.isfinite(p).all() for p in heads.parameters()):
            raise ValueError("强化学习参数异常")
    return None if audit else heads
