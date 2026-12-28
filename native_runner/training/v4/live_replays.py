"""从本地纯内存对局日志提取可审计的离线训练轨迹。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from native_runner.battle_env import TOWER_LAYOUT
from native_runner.contracts import EpisodeConfigV1
from native_runner.timeline import load_game_mode_timeline

from .expert import FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS


TOWERS = {(owner, x, y) for _, owner, _, x, y in TOWER_LAYOUT}
KING_IDS = {(9000, 3000): 0, (9000, 29000): 1}
TIMELINE = load_game_mode_timeline(72000006).timeline
MAX_OBSERVED_TICKS = 8
MAX_ROTATION_INTERVAL_TICKS = 16


def read_jsonl(path: Path, *, allow_gaps: bool = False) -> Iterable[dict | None]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("JSONL 行必须为对象")
            except ValueError:
                if not allow_gaps:
                    raise
                row = None
            yield row


@dataclass
class LiveFrame:
    tick: int
    owner: int
    elixir: int
    hand: tuple[int, ...]
    cycle: tuple[int, ...]
    objects: list[dict]
    exact_tick: bool


@dataclass
class LiveReplay:
    tag: str
    source: Path
    kind: str
    deck: tuple[int, ...]
    frames: list[LiveFrame]
    result: float
    terminal_tick: int
    terminal_time: float
    owner: int


def _elixir_raw(value) -> int | None:
    if type(value) in (int, float) and math.isfinite(value) and 0.0 <= value <= 10.0:
        return round(value * 10000)
    return None


def _cards(values) -> tuple[int, ...]:
    return tuple(values) if isinstance(values, list) and all(type(v) is int and v > 0 for v in values) else ()


def _object(oid, owner, cid, x, y, hp, max_hp, tx=None, ty=None, shield=None) -> dict | None:
    if (type(oid) is not int or oid <= 0 or owner not in (0, 1) or type(cid) is not int
            or type(x) is not int or type(y) is not int or not (0 <= x <= 18000 and 0 <= y <= 32000)):
        return None
    if type(hp) is not int or type(max_hp) is not int or not 0 <= hp <= max_hp or max_hp == 0:
        return None
    return {"nativeObjectId": oid, "owner": owner, "cardId": cid, "x": x, "y": y, "hp": hp,
            "maxHp": max_hp, "targetX": tx, "targetY": ty, "shield": shield}


def _objects(rows: Iterable[dict | None]) -> list[dict]:
    unique = {}
    for row in rows:
        if row is not None:
            unique.setdefault((row["owner"], row["nativeObjectId"]), row)
    return [{**row, "slot": index} for index, row in enumerate(unique.values())]


def _partition(hand: tuple[int, ...], cycle: tuple[int, ...], deck: tuple[int, ...]) -> bool:
    return len(hand) == len(cycle) == 4 and len(set(hand + cycle)) == 8 and set(hand + cycle) == set(deck)


def _rotation(
    before: LiveFrame, after: LiveFrame, costs: dict[int, int], *, max_ticks: int = MAX_OBSERVED_TICKS,
) -> tuple[int, int] | None:
    dt = after.tick - before.tick
    if not 0 < dt <= max_ticks or before.owner != after.owner or len(before.hand) != 4 or len(after.hand) != 4:
        return None
    played = set(before.hand) - set(after.hand)
    drawn = set(after.hand) - set(before.hand)
    if len(played) != 1 or len(drawn) != 1:
        return None
    played_card, drawn_card = played.pop(), drawn.pop()
    cost = costs.get(played_card)
    if cost is None or played_card == 28000006 or before.elixir < cost * 10000:
        return None
    elapsed = (TIMELINE.generated_raw(before.tick, after.tick) if before.exact_tick
               else TIMELINE.generated_raw(4900, 4900 + dt))
    spent = before.elixir - after.elixir
    if not cost * 10000 - elapsed - 300 <= spent <= cost * 10000 + 300:
        return None
    return played_card, drawn_card


def observed_gate(before: LiveFrame, after: LiveFrame, costs: dict[int, int]) -> int | None:
    """只标记间隔内证实的部署或等待，保留模糊片段供价值训练。"""
    dt = after.tick - before.tick
    if before.owner != after.owner or not POLICY_DECISION_TICKS <= dt <= MAX_OBSERVED_TICKS:
        return None
    rotation = _rotation(before, after, costs)
    if rotation is not None:
        played, drawn = rotation
        if before.cycle and after.cycle and (drawn,) + after.cycle != before.cycle + (played,):
            return None
        return 1
    mana = TIMELINE.generated_raw(before.tick, after.tick)
    if before.exact_tick:
        stable = abs(after.elixir - min(100_000, before.elixir + mana)) <= 350
    else:
        max_regen = TIMELINE.generated_raw(4900, 4900 + dt)
        stable = before.elixir - 300 <= after.elixir <= min(100_000, before.elixir + max_regen + 300)
        stable = stable and (after.elixir > before.elixir or after.objects != before.objects)
    if (len(before.hand) == 4 and before.hand == after.hand and before.cycle == after.cycle
            and stable):
        return 0
    return None


def attested_rotation_end(frames: list[LiveFrame], start: int, costs: dict[int, int]) -> int | None:
    """旧内存帧只证明区间内发生了一次扣水和轮转。"""
    before = frames[start]
    if before.exact_tick or len(before.cycle) != 4:
        return None
    changed_hand = None
    for index in range(start + 1, len(frames)):
        after = frames[index]
        duration = after.tick - before.tick
        if duration > MAX_ROTATION_INTERVAL_TICKS or after.owner != before.owner:
            break
        if before.hand == after.hand and before.cycle == after.cycle:
            if changed_hand is not None:
                break
            continue
        observed_hand = (set(after.hand), after.cycle)
        if changed_hand is not None and changed_hand != observed_hand:
            break
        changed_hand = observed_hand
        rotation = _rotation(before, after, costs, max_ticks=MAX_ROTATION_INTERVAL_TICKS)
        if rotation is None:
            continue
        played, drawn = rotation
        if (drawn,) + after.cycle == before.cycle + (played,) and duration > MAX_OBSERVED_TICKS:
            return after.tick
        break
    return None


def load_native_replay(path: Path) -> LiveReplay:
    from memreader.frames import normalize_frame

    rows = []
    for r in read_jsonl(path):
        if r.get("ok") is True and isinstance(r.get("players"), list):
            raw = r
            r = normalize_frame(raw)
            r["native_gids"] = {
                (item.get("owner"), item.get("nativeObjectId")): item["dataGlobalId"]
                for item in raw.get("objects", ()) if type(item.get("dataGlobalId")) is int
            }
        if r.get("type") == "state" and type(r.get("tick")) is int and r["tick"] >= 0:
            rows.append(r)
    worlds = {r.get("world") for r in rows}
    owners = {r["us"] for r in rows if r.get("us") in (0, 1)}
    if not rows or len(worlds) != 1 or None in worlds or len(owners) != 1:
        raise ValueError("存档缺少唯一对局或我方身份")
    owner = owners.pop()
    terminal = next((r for r in rows if r.get("finalized") is True), None)
    if terminal is None or terminal.get("winner") not in (0, 1):
        raise ValueError("存档缺少可核验的原生胜负")
    states = {}
    deck = ()
    for r in rows:
        if r["tick"] >= terminal["tick"] or r.get("us") != owner:
            continue
        player = (r.get("players") or {}).get(f"p{owner}") or {}
        found = _cards(player.get("deck"))
        if len(set(found)) != 8:
            continue
        if deck and deck != found:
            raise ValueError("对局内存的卡组槽位发生变化")
        deck = found
        hand = _cards(player.get("hand"))
        elixir = _elixir_raw(player.get("elixir"))
        if len(hand) != 4 or len(set(hand)) != 4 or not set(hand) <= set(deck) or elixir is None:
            continue
        cycle = _cards(player.get("cycle"))
        objects = _objects(
            _object(o.get("oid"), o.get("owner"), o.get("cardId"), o.get("x"), o.get("y"),
                    o.get("hp"), o.get("maxHp"), o.get("tx"), o.get("ty"), o.get("shield"))
            for o in (r.get("towers") or []) + (r.get("entities") or [])
        )
        gids = r.get("native_gids", {})
        for item in objects:
            identity = (item["owner"], item["nativeObjectId"])
            if identity in gids:
                item["dataGlobalId"] = gids[identity]
        states[r["tick"]] = LiveFrame(r["tick"], owner, elixir, hand,
                                     cycle if _partition(hand, cycle, deck) else (), objects, True)
    frames = [states[tick] for tick in sorted(states)]
    return LiveReplay(path.stem, path, "native", deck, frames, 1.0 if terminal["winner"] == owner else -1.0,
                      terminal["tick"], float(terminal.get("t_ms") or 0) / 1000.0, owner)


def _memory_ends(logs: Path, rejected: Counter) -> Iterable[tuple[str, float, int, str]]:
    for path in sorted(logs.glob("events_inner_*.jsonl")):
        opened, closed, inspected = {}, {}, {}
        for row in read_jsonl(path, allow_gaps=True):
            if row is None:
                opened.clear()
                closed.clear()
                inspected.clear()
                rejected["事件日志坏行"] += 1
                continue
            battle, kind = row.get("battle"), row.get("kind")
            if kind == "memfeed_open":
                opened[battle] = row.get("match_id")
                closed.pop(battle, None)
                inspected.pop(battle, None)
            elif kind == "memfeed_close":
                closed[battle] = row
            elif kind == "memnav_end_check":
                inspected[battle] = row["t"]
            elif kind == "battle_end":
                tag = opened.pop(battle, None)
                close = closed.pop(battle, {})
                check = inspected.pop(battle, None)
                if (tag and close.get("graph") is True and close.get("us_side_src") == "identity"
                        and close.get("us_side") in (0, 1) and row.get("real") is True
                        and row.get("crowns_authority") == "tower" and row.get("result") in ("win", "loss")
                        and check is not None and abs(row["t"] - check) <= 2
                        and abs(row["t"] - close["t"]) <= 2):
                    yield tag, row["t"], close["us_side"], row["result"]


def _legacy_terminal(directory: Path, time_end: float, owner: int, result: str) -> float | None:
    outcome = directory / "outcome_trace.jsonl"
    if not outcome.is_file():
        return None
    dead = "enemy_king" if result == "win" else "our_king"
    alive = "our_king" if result == "win" else "enemy_king"
    for row in read_jsonl(outcome):
        if row.get("us_side_source") != "identity" or row.get("us_side") != owner:
            continue
        observed_time = row["timestamp_ns"] / 1e9
        if not 0.0 <= time_end - observed_time <= 10.0:
            continue
        towers = row.get("towers") or {}
        if (towers.get(dead, {}).get("hp") == 0 and towers[dead].get("max_hp", 0) > 0
                and towers.get(alive, {}).get("hp", 0) > 0):
            return observed_time
    return None


def _legacy_frames(directory: Path, time_end: float, owner: int) -> LiveReplay:
    with (directory / "entity_integrity.jsonl").open(encoding="utf-8") as source:
        opened = json.loads(next(source))
    if opened.get("event_type") != "feed_open" or opened.get("match_id") != directory.name:
        raise ValueError("缺少内存流开局身份")
    deck = _cards(opened.get("our_deck"))
    if len(set(deck)) != 8:
        raise ValueError("缺少本局完整卡组")
    origin = opened["timestamp_ns"] / 1e9
    terminal_tick = round((time_end - origin) * 20)
    path = directory / "obs_dump.jsonl"
    states = {}
    for r in read_jsonl(path):
        tick = round(r["t"] * 20)
        if (r.get("us_side") != owner or r.get("hand_live") is not True
                or not FIRST_POLICY_DECISION_TICK <= tick < terminal_tick):
            continue
        hand = _cards(r.get("hand"))
        queue = _cards(r.get("queue"))
        elixir = _elixir_raw(r.get("elixir"))
        if queue[:4] != hand or not _partition(hand, queue[4:], deck) or elixir is None:
            continue
        if not r.get("tower_ents"):
            continue
        towers = [
            _object(oid, side, -1, x, y, hp, max_hp)
            for side, x, y, hp, max_hp, oid, *_ in r["tower_ents"]
            if (side, x, y) in TOWERS
        ]
        units = [
            _object(oid, side, cid, x, y, hp, max_hp)
            for side, cid, x, y, hp, max_hp, oid, *_ in r.get("entities") or []
            if cid > 0
        ]
        states[tick] = LiveFrame(tick, owner, elixir, hand, queue[4:], _objects(towers + units), False)
    frames = [states[tick] for tick in sorted(states)]
    return LiveReplay(directory.name, path, "memfeed", deck, frames, 0.0, terminal_tick, time_end, owner)


def load_legacy_replays(logs: Path, native: list[LiveReplay]) -> tuple[list[LiveReplay], Counter]:
    accepted, rejected = [], Counter()
    seen = set()
    for tag, end, owner, result in _memory_ends(logs, rejected):
        if tag in seen:
            rejected["重复对局"] += 1
            continue
        seen.add(tag)
        directory = logs / "battles" / tag
        try:
            terminal = _legacy_terminal(directory, end, owner, result)
        except (OSError, ValueError, KeyError, TypeError):
            rejected["终局日志损坏"] += 1
            continue
        if terminal is None:
            rejected["缺少独立内存王塔终局"] += 1
            continue
        if any(abs(terminal - match.terminal_time) <= 15.0 for match in native):
            rejected["与原生档终局时间重叠"] += 1
            continue
        try:
            replay = _legacy_frames(directory, terminal, owner)
        except (OSError, ValueError, KeyError, StopIteration):
            rejected["缺少可用内存帧或卡组"] += 1
            continue
        replay.result = 1.0 if result == "win" else -1.0
        accepted.append(replay)
    return accepted, rejected


def terminal_return(tick: int, terminal_tick: int, result: float, potential: float,
                    *, gamma: float, shaping: float) -> float:
    """按原生拍折扣终局回报，终局势函数固定为零。"""
    return gamma ** ((terminal_tick - tick) / POLICY_DECISION_TICKS) * result - shaping * potential


def raw_observation(frame: LiveFrame, episode: EpisodeConfigV1, *, tick_offset: int = 0) -> dict:
    deck = episode.deck0
    slots = {cid: i for i, cid in enumerate(deck)}
    hand = [{"cardId": c, "deckSlot": slots[c], "handIndex": i} for i, c in enumerate(frame.hand)]
    cycle = [{"cardId": c, "deckSlot": slots[c], "cycleIndex": i} for i, c in enumerate(frame.cycle)]
    actors = [
        {"owner": frame.owner, "elixirRaw": frame.elixir,
         "deck": [{"cardId": c, "deckSlot": i} for i, c in enumerate(deck)],
         "hand": hand, "cycle": cycle, "nextCard": cycle[0]},
        {"owner": 1 - frame.owner, "elixirRaw": 60000},
    ]
    return {"ok": True, "tick": frame.tick + tick_offset, "players": actors, "objects": frame.objects}
