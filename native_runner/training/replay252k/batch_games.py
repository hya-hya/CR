"""同一离线 FL16 连接中的多局采集、原生轨迹与策略更新。"""

from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import orjson
import torch
import zstandard

from native_runner.arena import OccupiedFootprintV1, card_placement_mask, native_building_footprint
from native_runner.arena import uses_entity_deployment_center
from native_runner.battle_env import TOWER_LAYOUT
from native_runner.building_placement_profiles import building_placement_profile
from native_runner.contracts import content_hash
from native_runner.match_factory import MatchConfig
from native_runner.royaleapi_replay import resolve_native_card
from native_runner.training.cpp_loader import load_python
from native_runner.training.v4.offline_backend import _validated_identity
from native_runner.training.v4.offline_backend_fl16 import _encode, _match_payload, prepare_training_match

from . import duel, reinforcement as rl, tactics, volume
from .batch_actor import BatchActor
from .batch_field import Battlefield
from .model import cuts, prefix_rotation
from .training_core import ops

HERE = Path(__file__).resolve().parent
SOURCES = (HERE / "batch_host.cpp", HERE / "batch_rows.inc", HERE / "batch_trace.inc",
           HERE.parents[2] / "fl_royale/baseline/native_runner/probe/ppo_packets_v16.h")


@cache
def collector():
    return load_python(SOURCES[0], "cr_fl16_batch", SOURCES[1:])


def geometry(spec, ruleset, form="base"):
    """对四座边塔的全部存活组合复用正式落点规则。建筑动态占位由当前原生帧叠加。"""
    result = np.zeros((2, 16, 576), np.uint8)
    for destroyed in range(16):
        towers = []
        lanes = [[], []]
        for slot, owner, kind, x, y in TOWER_LAYOUT:
            if kind != "king" and destroyed & (1 << (2 * owner + slot % 3 - 1)):
                lanes[1 - owner].append(kind.removeprefix("princess_"))
                continue
            size = 4 if kind == "king" else 3
            towers.append(OccupiedFootprintV1(x, y, size, size, f"tower:{slot}:{kind}"))
        for owner in (0, 1):
            mask = card_placement_mask(spec, owner, ruleset_id=ruleset, form=form,
                                       destroyed_enemy_princess_lanes=lanes[owner],
                                       active_tower_footprints=towers, occupied_building_footprints=())
            cells = np.asarray(mask.rows, np.uint8).ravel()
            result[owner, destroyed] = cells if owner else cells[::-1]
    return result


def tables(env, cards):
    ids = set().union(duel.HOG, *duel.pool(cards))
    masks = np.zeros((124, 2, 16, 576), np.uint8)
    specs, shapes = [], {}
    for index, key in enumerate(cards[1:], 2):
        cid = resolve_native_card(key).card_id
        if cid not in ids:
            continue
        spec = env.card_specs[cid]
        width = height = 0
        if spec.kind.value == "building":
            profile = building_placement_profile(cid)
            if not profile or profile.blocked:
                raise ValueError(f"建筑 {cid} 缺少已确认的放置规则")
            if profile.stationary_collision_rectangle:
                footprint = native_building_footprint(spec)
                width, height = footprint.width_tiles, footprint.height_tiles
        # 同一牌类、部署区域、实体判定和足迹才可共用格表，费用和轮转仍逐拍实读。
        signature = (spec.kind, spec.target_schema.placement_mask_key, uses_entity_deployment_center(spec),
                     width, height)
        if signature not in shapes:
            shapes[signature] = geometry(spec, env.ruleset_id)
        masks[index] = shapes[signature]
        specs.append((cid, index, width, height))
    if {s[0] for s in specs} != ids:
        raise ValueError("卡池与策略词表不一致")
    return specs, masks


def cross_matches(fixtures):
    return [(MatchConfig(deck0=deck if owner else duel.HOG, deck1=duel.HOG if owner else deck,
                         seed=int(seed) + 1, location=15000000), owner)
            for deck, seed, owners in fixtures for owner in owners]


def archive(directory, batch, i, game, config, identity):
    evidence = game["native"]
    name = f"{game['seed']}-{uuid.uuid4().hex[:12]}.jsonl.zst"
    path = directory / name
    header = dict(type="configure", match=config, identity=identity, generation=evidence["generation"],
                  match_sha256=evidence["match_sha256"], seed=game["seed"], trace=str(path))
    data = batch.trace_buffer(i, orjson.dumps(header, option=orjson.OPT_APPEND_NEWLINE))
    packed = zstandard.ZstdCompressor(level=2, write_checksum=True).compress(data)
    with path.open("xb") as f:
        f.write(packed)
        f.flush()
        os.fsync(f.fileno())
    actual = path.read_bytes()
    if actual != packed or not data.matches(zstandard.ZstdDecompressor().decompress(actual)):
        raise ValueError("批量原生记录落盘后无损复核失败")
    return dict(trace=name, trace_sha256=sha256(actual).hexdigest(), jsonl_sha256=sha256(data).hexdigest())


class Arena:
    def __init__(self, env, runtime, cards, directory):
        record = dict(env.training_identity)
        from .x86_arena import verify
        verify(record, runtime)
        if (record.pop("sha256") != runtime or content_hash(record) != runtime
                or record["backend"] != env.native.identity
                or record["exact_match"] is not False):
            raise ValueError("多局通道仅用于已核验的独立离线训练包")
        self.native = env.native
        self.width = volume.ARENA_GAMES
        self.specs, self.masks = tables(env, cards)
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.timings = []
        self.generation = 0
        self.host = collector()

    def play(self, actor, matches, update=None, *, rows=None):
        start = perf_counter()
        if self.width != 1024 or actor.width != self.width or len(matches) != self.width:
            raise ValueError("本机 x86 场地需要 1024 局满批和逐拍决策")
        skills = actor.skills
        if update is None:
            if rows is not None:
                raise ValueError("无学习或归档回调时不能请求决策表")
        elif rows not in ("ppo", "observations"):
            raise ValueError("仅支持 PPO 或观测归档")
        configs = [_match_payload(prepare_training_match(m)) for m, _ in matches]
        for c in configs:
            for o in (0, 1):
                deck = c["battle"][f"deck{o}"]
                if (not skills and any(x.get("el", 0) for x in deck["sp"])) or deck["sc"][0]["d"] != duel.RECIPE["tower"]:
                    raise ValueError("批量路径只支持普通牌组与公主塔")
        fixtures = [_encode(c) for c in configs]
        hashes = [sha256(x.encode()).hexdigest() for x in fixtures]
        owners = [o for _, o in matches]
        seeds = [m.seed for m, _ in matches]
        decks = np.asarray([[[(x["d"], x["l"], x.get("el", 0)) if skills else (x["d"], x["l"]) for x in c["battle"][f"deck{o}"]["sp"]] for o in (0, 1)]
                            for c in configs], dtype=np.int32)
        actor.start()
        field = Battlefield(actor, self.specs, self.masks)
        batch = self.host.Batch(seeds, hashes, owners, decks, self.specs, cuts,
                                *field.buffers, self.generation)
        if getattr(actor, "visible_opponent_cells", False):
            batch.expose_opponent_cells(actor.visible_opponent_cells == "both")
        identity = self.native.confirm_identity()
        if (_validated_identity(identity) != self.native.identity or
                identity.get("wait_windows") != 1):
            raise ValueError("多局采集开始前环境变化")
        if identity.get("delta_v") != 1:
            raise ValueError("FL Royale 训练场缺少逐拍增量协议")
        if skills and (identity.get("skill_v") != 1 or identity.get("skill_delta_v") != 1):
            raise ValueError("原生训练包不支持逐决策拍的技能协议")
        mode = 4 if skills else 2
        t0 = perf_counter()
        data = self.native.batch_request(f"group {mode} " + "\t ".join(fixtures))
        received, engine_ns = len(data), self.native.batch_engine_ns
        bridge = perf_counter() - t0
        forward, windows = 0., 0
        try:
            while not batch.consume_indexed(data):
                t = perf_counter()
                field.update()
                picks = actor.sample(field)
                forward += perf_counter() - t
                message = batch.command(picks)
                t = perf_counter()
                data = self.native.batch_request(message)
                bridge += perf_counter() - t
                received += len(data)
                engine_ns += self.native.batch_engine_ns
                windows += 1
            summaries = batch.summaries()
            self.native._verify_identity()
        finally:
            self.native.release_batch()
        self.native._verify_identity()
        self.generation = summaries[-1][0]
        games = []
        for (m, owner), digest, summary in zip(matches, hashes, summaries, strict=True):
            gen, tick, result, ca, cb, a, b, frames = summary
            if tick <= 130 or frames != tick - 130 + 1:
                raise ValueError("逐拍采集未覆盖开局准备结束至终局")
            native = dict(generation=gen, seed=m.seed, match_sha256=digest, terminal_tick=tick,
                          result_raw=result, crowns=[ca, cb])
            game = dict(seed=m.seed, ticks=tick, reason="native_draw" if result == -1 else "native_final_result",
                        result={0: [1, -1], 1: [-1, 1], -1: [0, 0]}[result], executed=a + b,
                        native=native, decision_ticks=1, frames=frames)
            if owner != -1:
                game.update(hog_owner=owner, deck=list(m.deck0 if owner else m.deck1), plays=[a, b])
            games.append(game)
        if skills:
            counts = batch.skill_counts()
            for i, game in enumerate(games):
                game["skills"] = counts[2*i:2*i+2]
        resolved = perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            records = [pool.submit(archive, self.directory, batch, i, game, configs[i], identity)
                       for i, game in enumerate(games)]
            fit = None
            if update is not None:
                if rows == "ppo" and len(actor.policies) == 2:
                    arrays = batch.learner_rows()
                else:
                    arrays = batch.all_rows()
                fit = update(arrays)
            torch.cuda.synchronize()
            learned = perf_counter()
            for game, future in zip(games, records, strict=True):
                game["native"].update(future.result())
        stop = perf_counter()
        cost = dict(seconds=stop - start, collection=resolved - start, bridge=bridge, forward=forward,
                    received_bytes=received, engine=engine_ns / 1e9 if engine_ns else None,
                    learning=learned - resolved, archive_tail=stop - learned, windows=windows)
        self.timings.append(dict(stage="ppo" if len(actor.policies) == 1 else "duel", games=len(games), **cost))
        return games, fit, cost


class TrainingBatch:
    """同一局同一阵营只编码一次。因果注意力和逐行保存的轮转保证未来事件不可见。"""

    def __init__(self, model, arrays):
        histories, info, offsets, stats, legal = arrays
        device = next(model.parameters()).device
        self.device = device
        self.weights = dict(model.named_parameters())
        self.history = torch.as_tensor(histories, device=device).long()
        self.offsets = torch.as_tensor(offsets, device=device).long().contiguous()
        self.stats = torch.as_tensor(stats, dtype=torch.float64, device=device)
        raw = torch.as_tensor(info, device=device)
        self.lanes = raw[:, 0].contiguous()
        edges = torch.arange(len(histories) + 1, device=device, dtype=self.lanes.dtype)
        if (self.offsets.shape != edges.shape or self.stats.shape != (len(info), 5)
                or not len(info) or not len(histories) or not (
                    (self.lanes[0] == 0) & (self.lanes[-1] == len(histories) - 1)
                    & (self.lanes.diff() >= 0).all() & (self.offsets.diff() > 0).all()
                    & (torch.searchsorted(self.lanes, edges) == self.offsets).all())):
            raise ValueError("缺少一侧的训练决策或轨迹边界错误")
        self.positions = raw[:, 1].long()
        self.elixir = raw[:, 2:3].float() / 100000.
        self.slots = raw[:, 3:7]
        self.cards = raw[:, 7].long()
        self.cells = raw[:, 8].long()
        self.board = raw[:, 9:]
        self.legal = torch.as_tensor(legal, device=device).bool()
        self.played = self.cards != 0
        # 一批只压缩一次。按轨迹保存实际落点行，施法和等待都不占用合法格表。
        self.placed_rows = (self.cards >= 2).nonzero().flatten()
        if self.legal.shape != (len(self.placed_rows), 576):
            raise ValueError("落点索引与决策不一致")
        self.placement_offsets = torch.searchsorted(self.placed_rows, self.offsets)
        # 每个前缀只计算一次己方轮转。未见为零，低位保留可见落点。
        self.ages, self.previous = prefix_rotation(self.history, 2, with_cells=model.placement is not None)

    def groups(self, rng, lanes, *, unit=2):
        n = len(self.history)
        if lanes < unit or lanes % unit or n % unit:
            raise ValueError("学习批次不能拆分同局双方或换边组")
        # 沿用断点的排程随机流。只回传每条轨迹的长度供分配变长批次。
        order = torch.arange(n // unit, device=self.device) if rng is None else torch.as_tensor(
            rng.permutation(n // unit), device=self.device)
        order = (order[:, None] * unit + torch.arange(unit, device=self.device)).flatten()
        counts = torch.stack((self.offsets.diff(), self.placement_offsets.diff()))[:, order]
        lengths, placements = counts.tolist()
        start = 0
        for block in order.view(-1, unit).tensor_split((n + lanes - 1) // lanes):
            group = block.flatten()
            stop = start + len(group)
            sizes = lengths[start:stop]
            ends, placed_ends = counts[:, start:stop].cumsum(1)
            rows = torch.arange(sum(sizes), device=self.device)
            inverse = torch.searchsorted(ends, rows, right=True)
            shift = self.offsets[group + 1] - ends
            index = rows + shift[inverse]
            # 对合法格表执行同一排列。通过偏移量直接还原组内行号，避免逐组同步。
            cells = torch.arange(sum(placements[start:stop]), device=self.device)
            owners = torch.searchsorted(placed_ends, cells, right=True)
            legal = cells + (self.placement_offsets[group + 1] - placed_ends)[owners]
            placed = self.placed_rows[legal] - shift[owners]
            yield group, inverse, index, sizes, placed, legal
            start = stop

    def policy(self, lanes, inverse, index):
        prefix = (lanes[inverse], self.positions[index])
        previous = None if self.previous is None else self.previous[prefix]
        logits, h, u, cells = ops().trajectory_policy(self.history[lanes], inverse, prefix[1],
                                                      self.ages[prefix].long(), previous, self.weights)
        # 只展开本次前向的合法牌表，避免常驻数百万行的稠密掩码。
        blocked = torch.ones_like(logits, dtype=torch.bool)
        blocked.scatter_(1, self.slots[index].long(), False)
        blocked[:, 0] = True
        return logits.masked_fill(blocked, -torch.inf), h, u, cells

    def score(self, aux, lanes, inverse, index, sizes, played, legal):
        parts = self.policy(lanes, inverse, index)
        if hasattr(aux, "forms"):
            return aux.forms.score(aux, self, parts, lanes, inverse, index, played, legal)
        placed = index[played]
        if isinstance(aux, rl.Heads):
            if self.board.size(1) != tactics.BOARD:
                raise ValueError("局势策略缺少逐拍战场记录")
            board = self.board[index]
            if getattr(aux.tactics, "events", None) is not None:
                from .neural import public_events
                events = public_events(self.history[lanes], inverse, self.positions[index])
                board = torch.cat((board, events), 1)
            return aux.tactics.score(aux, parts, board, self.elixir[index], self.cards[index],
                                     played, self.cells[placed], self.legal[legal], self.weights)
        return ops().action_score(*parts, self.elixir[index], self.cards[index], played, self.cells[placed],
                                  self.legal[legal], aux, self.weights)

    def advantages(self):
        from .batch_returns import advantages
        return advantages(self.stats, self.offsets, rl.RECIPE).float()


POST_TOWER_RECIPE = "one-enemy-princess-tower-left-policy-weight-1.35-v1"

def ppo_update(model, heads, optimizer, rng, arrays, lanes):
    batch = TrainingBatch(model, arrays)
    if not hasattr(heads, "forms") and (batch.cards == 1).any():
        raise ValueError("普通策略收到施法动作")
    aux = heads if hasattr(heads, "tactics") else dict(heads.named_parameters())
    values, old = batch.stats[:, :2].float().T

    def batches(training):
        # 技能整批学习将相邻四组一起前向。随机排列、每组的 KL 闸和整遍梯度配额保持原样。
        fused = hasattr(heads, "forms") and len(batch.history) % (4 * lanes) == 0
        for group in batch.groups(rng if training else None, lanes * 4 if fused else lanes):
            _, _, index, lengths, _, _ = group
            scores = batch.score(aux, *group)
            if training and fused:
                # 同一视角的决策连续排列，切点取各原始组首条轨迹的起始行。
                sizes = [sum(lengths[i:i + lanes]) for i in range(0, len(lengths), lanes)]
                yield index, *scores, sizes
            else:
                yield index, *scores

    played = batch.played
    fit = rl.optimize(model, heads, optimizer, old, values, batch.advantages(),
                      played, batches, accumulate=True)
    return dict(decisions=len(old), **fit)
