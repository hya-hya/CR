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

from . import duel, reinforcement as rl, tactics
from .batch_actor import BatchActor
from .model import cuts
from .training_core import ops

HERE = Path(__file__).resolve().parent
SOURCES = (HERE / "batch_host.cpp", HERE / "batch_rows.inc", HERE / "batch_trace.inc",
           HERE.parents[2] / "fl_royale/baseline/native_runner/probe/ppo_packets_v16.h")


@cache
def collector():
    return load_python(SOURCES[0], "cr_fl16_batch", SOURCES[1:])


def geometry(spec, ruleset):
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
            mask = card_placement_mask(spec, owner, ruleset_id=ruleset, form="base",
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


def ppo_matches(seeds):
    return [(MatchConfig(deck0=duel.HOG, deck1=duel.HOG, seed=int(seed) + 1, location=15000000), -1)
            for seed in seeds]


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
    data = orjson.dumps(header, option=orjson.OPT_APPEND_NEWLINE) + batch.trace(i)
    packed = zstandard.ZstdCompressor(level=2, write_checksum=True).compress(data)
    with path.open("xb") as f:
        f.write(packed)
        f.flush()
        os.fsync(f.fileno())
    actual = path.read_bytes()
    if actual != packed or zstandard.ZstdDecompressor().decompress(actual) != data:
        raise ValueError("批量原生记录落盘后无损复核失败")
    return dict(trace=name, trace_sha256=sha256(actual).hexdigest(), jsonl_sha256=sha256(data).hexdigest())


class Arena:
    def __init__(self, env, runtime, cards, directory, width, stride, windows=6):
        record = dict(env.training_identity)
        if (record.pop("sha256") != runtime or content_hash(record) != runtime
                or record["mode"] != "fl16-offline" or record["backend"] != env.native.identity
                or record["exact_match"] is not False):
            raise ValueError("多局通道仅用于已核验的独立离线训练包")
        self.native = env.native
        self.width, self.stride, self.windows = width, stride, windows
        self.specs, self.masks = tables(env, cards)
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.timings = []
        self.generation = 0
        self.host = collector()

    def play(self, actor, matches, update, *, full_rows=False):
        start = perf_counter()
        if not 0 < len(matches) <= self.width or actor.width != self.width:
            raise ValueError("对局数量超出采集宽度")
        configs = [_match_payload(prepare_training_match(m)) for m, _ in matches]
        for c in configs:
            for o in (0, 1):
                deck = c["battle"][f"deck{o}"]
                if any(x.get("el", 0) for x in deck["sp"]) or deck["sc"][0]["d"] != duel.RECIPE["tower"]:
                    raise ValueError("批量路径只支持普通牌组与公主塔")
        fixtures = [_encode(c) for c in configs]
        hashes = [sha256(x.encode()).hexdigest() for x in fixtures]
        owners = [o for _, o in matches]
        seeds = [m.seed for m, _ in matches]
        decks = np.asarray([[[(x["d"], x["l"]) for x in c["battle"][f"deck{o}"]["sp"]] for o in (0, 1)]
                            for c in configs], dtype=np.int32)
        actor.start()
        draws = torch.randint(1, 16777217, (2 * self.width, 1440), dtype=torch.int32).numpy()
        dynamic = any(p.tactics is not None for p in actor.policies)
        windows_per_call = tactics.RECIPE["windows"] if dynamic else self.windows
        batch = self.host.Batch(self.width, self.stride, windows_per_call, draws, seeds, hashes, owners, decks, self.specs, cuts,
                                self.masks, actor.inputs, rl.RECIPE["gamma"], rl.RECIPE["shaping_beta"],
                                self.generation)
        identity = self.native.confirm_identity()
        if (_validated_identity(identity) != self.native.identity or
                identity.get("wait_windows", 1) < self.windows):
            raise ValueError("多局采集开始前环境变化")
        delta = identity.get("delta_v") == 1
        t0 = perf_counter()
        data = self.native.batch_request(("group 2 " if delta else "group 1 ") + "\t ".join(fixtures))
        received, engine_ns = len(data), self.native.batch_engine_ns
        bridge = perf_counter() - t0
        forward, windows = 0., 0
        try:
            while not batch.consume(data, delta):
                t = perf_counter()
                picks = actor.sample()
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
            native = dict(generation=gen, seed=m.seed, match_sha256=digest, terminal_tick=tick,
                          result_raw=result, crowns=[ca, cb])
            game = dict(seed=m.seed, ticks=tick, reason="native_draw" if result == -1 else "native_final_result",
                        result={0: [1, -1], 1: [-1, 1], -1: [0, 0]}[result], executed=a + b,
                        native=native, decision_ticks=self.stride, frames=frames)
            if owner != -1:
                game.update(hog_owner=owner, deck=list(m.deck0 if owner else m.deck1), plays=[a, b])
            games.append(game)
        resolved = perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            records = [pool.submit(archive, self.directory, batch, i, game, configs[i], identity)
                       for i, game in enumerate(games)]
            fit = update(batch.arrays(owners[0] != -1 and not full_rows)) if update is not None else None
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

    def __init__(self, model, arrays, *, shifts=None):
        histories, info, memory, stats, legal = arrays
        device = next(model.parameters()).device
        self.device = device
        self.weights = dict(model.named_parameters())
        self.history = torch.as_tensor(histories, device=device).long()
        self.lanes = info[:, 0]
        self.shift = None
        if shifts is not None:
            if len(shifts) != len(histories) or not np.isfinite(shifts).all():
                raise ValueError("探索偏移与决策轨迹不符")
            self.shift = torch.as_tensor(shifts[self.lanes], dtype=torch.float32, device=device)
        self.offsets = np.searchsorted(self.lanes, np.arange(len(histories) + 1))
        if np.any(np.diff(self.offsets) < 1):
            raise ValueError("缺少一侧的训练决策")
        self.stats = stats
        x = torch.as_tensor(info, device=device).long()
        self.positions = x[:, 1]
        self.elixir = x[:, 2:3].float() / 100000.
        self.blocked = torch.ones((len(x), 124), dtype=torch.bool, device=device)
        self.blocked.scatter_(1, x[:, 3:7], False)
        self.blocked[:, 0] = True
        self.cards = x[:, 7]
        self.cells = x[:, 8]
        self.board = x[:, 9:]
        self.legal = torch.as_tensor(legal, device=device).bool()
        mem = torch.as_tensor(memory, device=device)
        self.ages = mem[:, :124].long()
        self.previous = mem[:, 124:] if model.placement is not None else None
        self.played = info[:, 7] != 0

    def groups(self, rng, lanes, *, unit=2):
        # PPO 一局双侧同批，交叉一组换边四侧同批。均分尾批，避免只剩极少数对局。
        n = len(self.history)
        if lanes < unit or lanes % unit or n % unit:
            raise ValueError("学习批次不能拆分同局双方或换边组")
        order = rng.permutation(n // unit)
        for block in np.array_split(order, (n + lanes - 1) // lanes):
            group = (block[:, None] * unit + np.arange(unit)).ravel()
            ids = np.concatenate([np.arange(self.offsets[j], self.offsets[j + 1]) for j in group])
            inverse = np.repeat(np.arange(len(group)), self.offsets[group + 1] - self.offsets[group])
            yield (torch.as_tensor(group, device=self.device), torch.as_tensor(inverse, device=self.device),
                   torch.as_tensor(ids, device=self.device), ids)

    def policy(self, lanes, inverse, index):
        previous = None if self.previous is None else self.previous[index]
        logits, h, u, cells = ops().trajectory_policy(self.history[lanes], inverse, self.positions[index],
                                                      self.ages[index], previous, self.weights)
        return logits.masked_fill(self.blocked[index], -torch.inf), h, u, cells

    def score(self, aux, lanes, inverse, index, ids):
        parts = self.policy(lanes, inverse, index)
        played = torch.as_tensor(np.flatnonzero(self.played[ids]), device=self.device)
        placed = played if isinstance(index, slice) else index[played]
        if isinstance(aux, rl.Heads):
            if self.board.size(1) != tactics.BOARD:
                raise ValueError("局势策略缺少逐拍战场记录")
            board = self.board[index]
            if getattr(aux.tactics, "events", None) is not None:
                from .neural import public_events
                events = public_events(self.history[lanes], inverse, self.positions[index])
                board = torch.cat((board, events), 1)
            return aux.tactics.score(aux, parts, board, self.elixir[index], self.cards[index],
                                     played, self.cells[placed], self.legal[placed], self.weights,
                                     shift=None if self.shift is None else self.shift[index])
        return ops().action_score(*parts, self.elixir[index], self.cards[index], played, self.cells[placed],
                                  self.legal[placed], aux, self.weights)

    def advantages(self):
        vals = self.stats
        pieces = []
        for a, b in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            pieces.extend(ops().advantages(vals[a:b, 2].tolist(), vals[a:b, 0].tolist(), vals[a:b, 3].tolist(),
                                           rl.RECIPE["gamma"], rl.RECIPE["gae_lambda"], rl.RECIPE["mc_mix"]))
        return torch.tensor(pieces, dtype=torch.float32, device=self.device)


def ppo_update(model, heads, optimizer, rng, arrays, lanes, *, shifts=None):
    batch = TrainingBatch(model, arrays, shifts=shifts)
    aux = heads if hasattr(heads, "tactics") else dict(heads.named_parameters())
    values, old = torch.as_tensor(batch.stats[:, :2], device=batch.device, dtype=torch.float32).T

    def batches(training):
        if not training:
            full = slice(None)
            inverse = torch.as_tensor(batch.lanes, device=batch.device).long()
            yield full, *batch.score(aux, full, inverse, full, full)
        else:
            for group in batch.groups(rng, lanes):
                yield group[2], *batch.score(aux, *group)

    fit = rl.optimize(model, heads, optimizer, old, values, batch.advantages(),
                      torch.as_tensor(batch.played, device=batch.device), batches)
    return dict(decisions=len(old), **fit)


def cross_update(model, optimizer, rng, arrays, lanes):
    batch = TrainingBatch(model, arrays)
    total, steps = 0., 0
    if not batch.played.all():
        raise ValueError("交叉监督不能包含等待行")
    counts = np.diff(batch.offsets)
    outcomes = batch.stats[batch.offsets[:-1], 4]
    if not np.array_equal(batch.stats[:, 4], np.repeat(outcomes, counts)):
        raise ValueError("同一阵营轨迹出现冲突终局")
    log_weights = duel.paired_log_weights(counts, outcomes)
    weights = torch.as_tensor(log_weights, device=batch.device, dtype=torch.float32)
    for group, inverse, index, _ in batch.groups(rng, lanes, unit=4):
        logits, _, u, previous = batch.policy(group, inverse, index)
        loss = ops().transfer_loss(logits, u, previous, batch.cards[index], batch.cells[index], batch.legal[index],
                                   weights[index], rl.placement_weights(model))
        if not torch.isfinite(loss):
            raise ValueError("交叉博弈损失异常")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        total += loss.item() * len(group)
    return dict(steps=steps, plays=len(batch.played), loss=total / len(counts))
