"""强化学习的概率、梯度、阵营和终局契约。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_runner.contracts import ActionMaskV1, EventV1, ObservationTier, ObservationV1, TerminalV1
from native_runner.training.replay252k import duel, reinforcement as rl
from native_runner.training.replay252k.model import Policy

START = (0,) * 7
RUNTIME = "a" * 64


def observation(owner, tick, terminal=None, events=()):
    grid = [[True] * 18 for _ in range(32)]
    grid[0][0] = False
    mask = ActionMaskV1(hand_slots=(True, True, False, False), reasons={"effective_elixir": 8},
                        placement_masks={str(i): dict(visible_card_id=i + 2, row_major=grid) for i in range(2)})
    return ObservationV1(tier=ObservationTier.FAIR, owner=owner, tick=tick, events=events,
                         terminal=terminal or TerminalV1(), action_mask=mask)


def test_history_rotation_and_privacy():
    events = (EventV1(100, "action_executed", owner=0, card_id=2, position=(500, 1500)),)
    for owner, cell in ((0, 558), (1, 0)):
        history, seen = [START], set()
        for _ in range(2):
            rl.observe(history, seen, observation(owner, 105, events=events), {2: 3})
        assert len(history) == 2 and history[1][:3] == (3, 2 - owner, cell)


def test_offline_actor_rewards_follow_side():
    heads = rl.Heads()
    hidden = torch.randn(1, 2, 192, requires_grad=True)
    card = torch.zeros(1, 2, 124, requires_grad=True)
    cell = torch.zeros(1, 2, 576, requires_grad=True)
    target = torch.tensor([[[2, 1, 5], [2, 2, 5]]])
    loss, stats = rl.offline_loss(heads, hidden, (None, card, None, cell), target, torch.tensor([1.]))
    loss.backward()
    assert stats[0] == 2 and heads.value.bias.grad.item() > 0
    for grad in (card.grad, cell.grad):
        torch.testing.assert_close(grad[0, 0], grad[0, 1] * np.exp(2))


class ContractEnv:
    """只测试采集器的接口，不产生训练产物。"""

    def __init__(self, truncated=False, identity=RUNTIME):
        self.native = SimpleNamespace(verify_training_result=lambda: identity)
        self.truncated = truncated

    def reset(self, **kwargs):
        assert kwargs["options"]["decision_ticks"] == 1
        self.tick = 90
        return {i: observation(i, self.tick) for i in range(2)}, {}

    def step(self, commands, **kwargs):
        assert all(cmd.next_decision_ticks == 1 for cmd in commands.values())
        self.tick += 1
        done = self.tick == 93
        events = []
        for i, cmd in commands.items():
            if cmd.kind == rl.ActionKind.WAIT:
                continue
            assert cmd.target_grid != (0, 0)
            x, y = cmd.target_grid
            events.append(EventV1(self.tick, "action_executed", owner=i, card_id=cmd.hand_slot + 2,
                                  position=(x * 1000 + 500, y * 1000 + 500)))
        terminal = TerminalV1(True, 0, (1., -1.), "test", self.tick) if done else None
        return ({i: observation(i, self.tick, terminal, events) for i in range(2)},
                {0: float(done), 1: -float(done)}, {"__all__": done}, {"__all__": self.truncated}, {})


def test_ppo_two_sides_and_shared_encoder():
    torch.manual_seed(42)
    model = Policy(placement_memory=True, rotation_context=True)
    heads = rl.Heads()
    heads.gate.bias.data.fill_(30.)
    args = model, heads, {2: 2, 3: 3}, SimpleNamespace(seed=1), RUNTIME
    for env in (ContractEnv(True), ContractEnv(identity="b" * 64)):
        with pytest.raises(ValueError):
            rl.collect(env, *args)
    rows, report = rl.collect(ContractEnv(), *args)
    assert len(rows) == 6 and report["result"] == [1, -1]
    assert rows[2].advantage == 1 and rows[5].advantage == -1
    mix = rl.RECIPE["mc_mix"]
    assert rows[0].advantage == pytest.approx((1 - mix) * (.9997 * .95) ** .4 + mix * .9997 ** .4)
    params = [model.emb[0].weight, model.card[2].weight, model.other[2].weight, heads.value.weight]
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=1e-6, weight_decay=0)
    result = rl.update(model, heads, optimizer, rows, np.random.default_rng(71))
    assert result["steps"] == 2 and all(not torch.equal(old, p) for old, p in zip(before, params))
    rows[0].old_logp += .1
    with pytest.raises(AssertionError):
        rl.update(model, heads, optimizer, rows, np.random.default_rng(71))


def test_wait_probability_and_checkpoint_contract():
    model, heads = Policy(), rl.Heads()
    heads.gate.bias.data.fill_(-100.)
    cmd, row = rl.decide(model, heads, observation(1, 90), [START], {2: 2, 3: 3}, 5)
    assert not row.card and cmd.target_grid is None
    logp, _ = rl.score(model, heads, [row])
    assert logp.item() == pytest.approx(row.old_logp)
    restored = rl.restore(dict(rl_recipe=rl.RECIPE, rl_heads=heads.state_dict()))
    torch.testing.assert_close(heads.gate.bias, restored.gate.bias)
    with pytest.raises(ValueError):
        rl.restore(dict(rl_recipe={}, rl_heads=heads.state_dict()))
    with pytest.raises(ValueError):
        rl.validate({"reinforcement": {"steps": 0}})


def test_round_evidence_and_fresh_games():
    model, heads = Policy(), rl.Heads()
    heads.gate.bias.data.fill_(30.)
    opt = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=1e-6, weight_decay=0)
    rng = np.random.default_rng(193)
    games, decisions = [], []
    for seed in rng.choice(2**31 - 1, 2, replace=False):
        match = rl.MatchConfig(deck0=duel.HOG, deck1=duel.HOG, seed=int(seed)+1, location=15000000)
        assert match.deck0 == match.deck1 and len(match.deck0) == 8
        rows, game = rl.collect(ContractEnv(), model, heads, {2: 2, 3: 3}, match, RUNTIME)
        games.append(game)
        decisions.extend(rows)
    data = dict(recipe=rl.RECIPE, runtime=RUNTIME, games=games, matches=2, decisions=len(decisions),
                offline_plays=24, awr=5., value_mse=.5, **rl.update(model, heads, opt, decisions, rng))
    rl.validate({"reinforcement": data})
    assert data["decisions"] == 12 and data["matches"] == 2
    assert data["games"][0]["seed"] != data["games"][1]["seed"]
    for key, value in (("runtime", ""), ("matches", 1), ("steps", 0), ("offline_plays", 0),
                       ("kl", float("nan")), ("games", data["games"][:1] * 2)):
        with pytest.raises(ValueError):
            rl.validate({"reinforcement": {**data, key: value}})


def test_outcome_alignment_and_holdout(tmp_path, monkeypatch):
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "part.parquet"
    table = pa.table(dict(replay_tag=["乙", "丙", "甲"], result=["defeat", "draw", "victory"]))
    pq.write_table(table, path)
    digest = hashlib.sha256(np.array([1, -1, 0], dtype=np.int8).tobytes()).hexdigest()
    monkeypatch.setitem(rl.RECIPE, "results_sha256", digest)
    result = rl.outcomes(tmp_path, list("甲乙丙"), np.array([0, 1]), "cpu")
    assert result[:2].tolist() == [1, -1] and torch.isnan(result[2])
    with pytest.raises(ValueError, match="不符"):
        rl.outcomes(tmp_path, list("乙甲丙"), np.array([0]), "cpu")


def test_tiebreak_waits_but_pays_last_decision():
    """最后五拍允许出牌，随后只推进引擎，结算奖励回传最后一行。"""
    class Tiebreak(ContractEnv):
        def reset(self, **kwargs):
            self.tick = 5995
            return {i: observation(i, self.tick) for i in (0, 1)}, {}

        def step(self, commands, **kwargs):
            events = []
            for owner, command in commands.items():
                if self.tick >= 6000:
                    assert command.kind == rl.ActionKind.WAIT
                    continue
                assert command.kind == rl.ActionKind.PLAY_CARD
                x, y = command.target_grid
                events.append(EventV1(self.tick + 1, "action_executed", owner=owner, card_id=command.hand_slot+2,
                                      position=(1000*x+500, 1000*y+500)))
            self.tick += 1
            done = self.tick == 6144
            terminal = TerminalV1(True, 0, (1., -1.), "test", self.tick) if done else None
            return ({i: observation(i, self.tick, terminal, events) for i in (0, 1)},
                    {0: float(done), 1: -float(done)}, {"__all__": done}, {"__all__": False}, {})

    heads = rl.Heads()
    heads.gate.bias.data.fill_(100.)
    rows, game = rl.collect(Tiebreak(), Policy(), heads, {2: 2, 3: 3}, SimpleNamespace(seed=1), RUNTIME)
    assert len(rows) == game["executed"] == 10
    for i, row in enumerate(rows[4::5]):
        assert row.duration == pytest.approx((6144-5999) / 5)
        assert row.reward == pytest.approx((-1)**i * rl.RECIPE["gamma"]**(144 / 5))


@pytest.mark.parametrize("with_cells", [False, True])
def test_last_rotation_matches_every_prefix(with_cells):
    from native_runner.training.replay252k.model import rotation_history

    rng = torch.Generator().manual_seed(28)
    history = torch.zeros(8, 288, 6, dtype=torch.long)
    history[:, 1:, 0] = torch.randint(1, 124, (8, 287), generator=rng)
    history[:, 1:, 1] = torch.randint(1, 3, (8, 287), generator=rng)
    history[:, 1:, 2] = torch.randint(0, 577, (8, 287), generator=rng)
    history[1, 1:4, :3] = torch.tensor([[2, 2, 576], [2, 1, 450], [2, 2, 0]])
    lengths = torch.tensor([1, 4, 19, 29, 73, 125, 200, 288])
    history[torch.arange(288)[None, :] >= lengths[:, None]] = 0
    idx = torch.arange(len(history)), lengths - 1
    ages, cells, _ = rotation_history(history, torch.full_like(history[..., 1], 2), with_cells=with_cells)
    actual, previous = rl.ops().last_rotation(history, with_cells)
    assert torch.equal(actual, ages[idx])
    if with_cells:
        assert torch.equal(previous, cells[idx]) and previous[1, 2] == 0
    else:
        assert previous is None


@pytest.mark.parametrize("owner", [0, 1])
def test_decision_cache_reuses_only_history(owner):
    from unittest.mock import patch

    torch.manual_seed(81)
    model, heads = Policy(placement_memory=True, rotation_context=True).eval(), rl.Heads()
    with torch.no_grad():
        heads.gate.weight[0, -1] = 10
    base = observation(owner, 100)
    changed = replace(base, tick=105, action_mask=replace(
        base.action_mask, hand_slots=(False, True, False, False), reasons={"effective_elixir": 9},
        placement_masks={"1": dict(visible_card_id=3, row_major=[[True] + [False]*17] + [[False]*18]*31)},
    ))
    history = (START, (2, 2, 10, 4, 6, 1, 90))
    stream = [(base, history), (changed, history), (changed, history + ((3, 1, 0, 5, 4, 2, 100),))]
    def sample(cache):
        torch.manual_seed(101)
        rows = [rl.decide(model, heads, obs, h, {2: 2, 3: 3}, 5, cache=cache) for obs, h in stream]
        return rows, torch.get_rng_state()

    ref, rng = sample(None)
    cache = rl._DecisionCache()
    with patch.object(rl, "_encode_rows", wraps=rl._encode_rows) as encode:
        actual, final_rng = sample(cache)
        assert encode.call_count == 2
    assert actual == ref and torch.equal(rng, final_rng)
    assert actual[1][0].target_grid == (0, 0) and actual[1][1].card == 3
    with pytest.raises(ValueError, match="采集"):
        rl.policy_features(model, [actual[0][1]], cache=cache)


def test_policy_features_match_full_history_outputs_and_gradients():
    from native_runner.training.replay252k.model import rotation_history

    torch.manual_seed(123)
    model = Policy(placement_memory=True, rotation_context=True)
    history = (START, (2, 2, 60, 4, 10, 1, 80), (3, 1, 0, 5, 10, 2, 100), (2, 2, 0, 6, 10, 3, 120))
    rows = [rl.Decision(history[:n], cards, 7.) for n, cards in
            ((1, (4,)), (2, (2, 3)), (3, (4, 5, 6)), (4, (7, 8, 9, 10)))]
    data = torch.tensor([row.history + (START,) * (4 - len(row.history)) for row in rows])[..., :6]
    side = torch.full_like(data[..., 1], 2)
    ages, cells, _ = rotation_history(data, side, with_cells=True)
    idx = torch.arange(4), torch.arange(4)
    h = model.encode(data)[idx]
    u = h + model.s(side[idx])
    scores = model.card_scores(u, ages[idx])
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for i, row in enumerate(rows):
        mask[i, list(row.cards)] = True
    expected = scores.masked_fill(~mask, -torch.inf), h, u, cells[idx]
    actual = rl.policy_features(model, rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def gradients(outputs):
        logits, hidden, context, _ = outputs
        loss = logits[mask].sum() + hidden.square().mean() + context.mean()
        return torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)

    torch.testing.assert_close(gradients(actual), gradients(expected), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_ppo_variable_history_precision_and_gradient(device):
    """长短历史混排时，逐条采样概率应与双精度重算一致，梯度仍回到原参数。"""
    from copy import deepcopy

    torch.manual_seed(71)
    model = Policy(placement_memory=True, rotation_context=True).to(device)
    heads = rl.Heads().to(device)
    actor, actor_heads = deepcopy(model).double(), deepcopy(heads).double()
    history = (START,) + tuple((2 + i % 8, 1 + i % 2, i if i % 2 else 0, i, 4, i, 20*i)
                               for i in range(1, 181))
    rows = []
    with torch.no_grad():
        for i, length in enumerate((1, 7, 97, 181, 32, 129)):
            actor_heads.gate.bias.fill_(30. if i % 2 else -30.)
            _, row = rl.decide(actor, actor_heads, observation(1, 90), history[:length], {2: 2, 3: 3}, 5)
            rows.append(row)
        # 统一策略后独立逐行复算已选动作，保留等待与实际出牌两种路径。
        actor_heads.load_state_dict(heads.state_dict())
        for row in rows:
            row.elixir = 4.73129
            row.old_logp = rl.score(actor, actor_heads, [row])[0].item()
    batch = rl.RolloutBatch(model, rows)
    ids, index = next(batch.minibatches(64, np.random.default_rng(91)))
    logp, values = batch.score(model, heads, ids, index, double=True)
    expected = logp.new_tensor([rows[i].old_logp for i in ids])
    assert logp.dtype == torch.float64
    torch.testing.assert_close(logp, expected, atol=1e-10, rtol=1e-10)
    (logp.sum() + values.sum()).backward()
    for param in (model.emb[0].weight, model.other[2].weight, heads.gate.weight, heads.value.weight):
        assert param.dtype == param.grad.dtype == torch.float32
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_shared_prefix_policy_matches_independent_gradients(device):
    """同拍重复等待、不同落点分叉和后续出牌都不能改变较短历史的轮转或梯度。"""
    torch.manual_seed(73)
    model = Policy(placement_memory=True, rotation_context=True).to(device).double()
    start = (START, (2, 2, 78, 4, 5, 1, 90))
    left = start + ((3, 1, 0, 5, 2, 2, 100), (4, 2, 48, 6, 4, 3, 120))
    right = start + ((4, 2, 53, 5, 2, 2, 100),)
    rows = [rl.Decision(h, (2, 3 + i), 5.) for i, h in enumerate((start, left, right, left, left[:3], right))]
    batch = rl.RolloutBatch(model, rows)
    ids, index = next(batch.minibatches(6, np.random.default_rng(14)))
    representatives, _ = batch._prefix_map(ids)
    assert len(representatives) == 2

    def evaluate(share):
        model.zero_grad(set_to_none=True)
        logits, hidden, u, cells = batch.policy(model, ids, index, share=share)
        (logits[:, 2].sum() + hidden.square().mean() + u.mean()).backward()
        return (logits.detach(), hidden.detach(), u.detach(), cells,
                [p.grad.clone() for p in model.parameters() if p.grad is not None])

    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 采样图")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gate_graph_preserves_rng_and_actions(dtype):
    model = Policy().cuda().to(dtype).eval()
    heads = rl.Heads().cuda().to(dtype)
    base = observation(1, 90)

    def sample(cache):
        torch.cuda.manual_seed(712)
        output = []
        for i in range(20):
            mask = replace(base.action_mask, hand_slots=(True, bool(i % 2), False, False),
                           reasons={"effective_elixir": 4.3517 + i / 10})
            history = (START,) if i < 7 else (START, (2, 2, 10, 4, 6, 1, 90))
            output.append(rl.decide(model, heads, replace(base, action_mask=mask), history, {2: 2, 3: 3},
                                    5, cache=cache))
        return output, torch.cuda.get_rng_state()

    expected, before = sample(None)
    cache = rl._DecisionCache()
    actual, after = sample(cache)
    assert cache.gate is not None and expected == actual and torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 前向图")
@pytest.mark.parametrize("double", [False, True])
@torch.no_grad()
def test_actor_graph_isolates_sides_and_refreshes_parameters(double):
    torch.manual_seed(111)
    model = Policy(placement_memory=True, rotation_context=True).cuda().eval()
    heads = rl.Heads().cuda().eval()
    actor = rl.Actor.ppo(model, heads) if double else rl.Actor(model, heads)
    left = (START, (2, 2, 77, 4, 4, 1, 90))
    right = (START, (2, 1, 0, 4, 4, 1, 90))

    def sample(use_graph):
        torch.cuda.manual_seed(781)
        caches = [rl._DecisionCache(actor=actor) for _ in range(2)] if use_graph else [None, None]
        results = []
        for i, history in enumerate(((START,), (START,), left, right, left, right)):
            owner = i % 2
            results.append(rl.decide(actor.model, actor.heads, observation(owner, 90 + i), history,
                                     {2: 2, 3: 3}, 5, cache=caches[owner]))
        return results, torch.cuda.get_rng_state()

    for step in range(2):
        if step:
            model.emb[0].weight[2, 0].add_(1)
            heads.value.bias.add_(5)
            if double:
                actor.refresh(model, heads)
        expected, before = sample(False)
        actual, after = sample(True)
        assert actual == expected and torch.equal(before, after)
        assert list(actor.graphs) == [2]


def test_policy_controls_wait_on_each_native_tick():
    # 两侧分别在第 91、92 拍出牌，检验连续等待与五拍窗口内部的行动。
    class TimingEnv(ContractEnv):
        def step(self, commands, **kwargs):
            for owner, cmd in commands.items():
                assert (cmd.kind == rl.ActionKind.PLAY_CARD) == (self.tick == 91 + owner)
            obs, *rest = super().step(commands, **kwargs)
            for owner, view in obs.items():
                reasons = {"effective_elixir": 10 if self.tick == 91 + owner else 8}
                obs[owner] = replace(view, action_mask=replace(view.action_mask, reasons=reasons))
            return obs, *rest

    model, heads = Policy(), rl.Heads()
    with torch.no_grad():
        heads.gate.weight[0, -1] = 1000.
        heads.gate.bias.fill_(-900.)
    rows, report = rl.collect(TimingEnv(), model, heads, {2: 2, 3: 3}, SimpleNamespace(seed=1), RUNTIME)
    assert report["executed"] == 2
    assert [bool(row.card) for row in rows] == [False, True, False, False, False, True]
    assert [row.duration for row in rows] == pytest.approx([.2] * 6)


def test_missing_native_tick_is_rejected():
    class Missing(ContractEnv):
        def step(self, commands, **kwargs):
            self.tick += 1
            return super().step(commands, **kwargs)

    with pytest.raises(ValueError, match="拍不连续"):
        rl.collect(Missing(), Policy(), rl.Heads(), {2: 2, 3: 3}, SimpleNamespace(seed=1), RUNTIME)
