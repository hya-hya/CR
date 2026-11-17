"""daybreak cr/search.py 等价物：placement search（候选落点分支推演）。

语义逐条对齐 daybreak：
  * 每个候选格在引擎的同一决策点上各自分支推演——daybreak 用 os.fork，
    我们用 NativeClashEnv 的进程内快照原语（snapshot-create/restore/
    release-snapshot，状态留在探针进程里，无 fork 依赖）。
  * 分支步骤：落点命令按部署延迟（issue→execute≈22t）入队 → step 到
    horizon 拍 → 打分。
  * 打分 = potential(冠差+双方塔损差) + material×(我方单位血和-敌方)/公主塔满血
    ——与 battle_env._potential 同式（KING_WEIGHT=1.0）。
  * 推演期间双方均不再出新牌（nobody plays in a copy）；对手已入队但
    我方尚不可见的命令在快照态中天然存在——所有分支共享同一隐藏命令，
    对相对排序无偏（daybreak 的 OPP_VISIBLE 剥离在他的 Python pending
    层做，native 快照不可剥离已注入命令，属已知近似差）。
  * 推演完恢复决策点快照并释放句柄——真实对局状态零污染。

用法：
    scores = placement_search(native, owner=0, hand_index=2,
                              cells=[(gx,gy), ...], horizon=160)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence

from .battle_env import TOWER_LAYOUT
from .cr_native_env import HandAction, NativeClashEnv

# daybreak DELAY = mean(PLAY_DELAY)≈22：分支按平均部署延迟落子。
DEFAULT_DELAY_TICKS = 22
DEFAULT_HORIZON_TICKS = 160
DEFAULT_MATERIAL = 0.3
WORLD_W, WORLD_H = 18000, 32000


@dataclass(slots=True)
class SearchOutcome:
    """单格推演结果：score=None 表示该分支失败（命令被拒/快照错误）。"""

    cell: tuple[int, int]          # 世界坐标格心（引擎命令口径）
    score: float | None
    tick_reached: int
    error: str | None = None


def _tower_rows(raw: Mapping[str, Any]) -> dict[int, tuple[int, str, float, float]]:
    """原生 obs objects → {tower_key: (owner, kind, hp, maxhp)}（按 TOWER_LAYOUT 坐标绑定）。"""
    rows: dict[int, tuple[int, str, float, float]] = {}
    objects = raw.get("objects", ())
    for entity_id, owner, kind, x, y in TOWER_LAYOUT:
        best = None
        for item in objects:
            if item.get("null"):
                continue
            if int(item.get("x", -1)) == x and int(item.get("y", -1)) == y \
                    and int(item.get("owner", -1)) == owner and item.get("maxHp") is not None:
                best = item
                break
        if best is not None:
            rows[entity_id] = (owner, kind, max(0.0, float(best.get("hp", 0.0))), float(best["maxHp"]))
    return rows


def _potential(owner: int, towers: Mapping[int, tuple[int, str, float, float]],
               init_hp: Mapping[int, float]) -> float:
    """battle_env._potential 同式：冠差 + 双方塔损差（owner 视角）。"""
    crowns = [0, 0]
    for entity_id, (t_owner, kind, hp, _mh) in towers.items():
        if hp <= 0.0:
            crowns[1 - t_owner] += 1
    value = float(crowns[owner] - crowns[1 - owner])
    for entity_id, (t_owner, _kind, hp, mh) in towers.items():
        initial = float(init_hp.get(entity_id, mh))
        loss = 1.0 - hp / max(1.0, initial)
        value += loss * (1.0 if t_owner != owner else -1.0)
    return value


def _unit_hp_sums(raw: Mapping[str, Any], owner: int) -> tuple[float, float]:
    """双方非塔单位 hp 总和（material 通道；塔与玩家根对象按坐标排除）。"""
    mine = theirs = 0.0
    tower_pos = {(x, y) for _eid, _o, _k, x, y in TOWER_LAYOUT}
    for item in raw.get("objects", ()):
        if item.get("null") or item.get("hp") is None:
            continue
        if (int(item.get("x", -1)), int(item.get("y", -1))) in tower_pos:
            continue
        hp = float(item["hp"])
        if hp <= 0.0:
            continue
        if int(item.get("owner", -1)) == owner:
            mine += hp
        elif int(item.get("owner", -1)) == 1 - owner:
            theirs += hp
    return mine, theirs


def _score(raw: Mapping[str, Any], owner: int, init_hp: Mapping[int, float],
           princess_hp: float, material: float) -> float:
    towers = _tower_rows(raw)
    mine, theirs = _unit_hp_sums(raw, owner)
    return _potential(owner, towers, init_hp) + material * (mine - theirs) / princess_hp


def princess_hp(init_towers: Mapping[int, tuple[int, str, float, float]]) -> float:
    """公主塔满血（material 归一单位）——daybreak princess_hp(start)。"""
    vals = [mh for _e, (_o, kind, _h, mh) in init_towers.items() if kind.startswith("princess")]
    return max(vals) if vals else 1.0


def placement_search(
    native: NativeClashEnv,
    *,
    owner: int,
    hand_index: int,
    cells: Sequence[tuple[int, int]],
    horizon: int = DEFAULT_HORIZON_TICKS,
    material: float = DEFAULT_MATERIAL,
    delay_ticks: int = DEFAULT_DELAY_TICKS,
    step_chunk: int = 5,
    timeout_s: float = 30.0,
) -> list[SearchOutcome]:
    """对同一决策点的每个候选格各跑一条快照分支并打分。

    native   = 该 worker 独占的 NativeClashEnv（推演期间不得被别处步进）
    cells    = [(x,y)] 世界坐标格心（18k×32k 命令口径，通常= (gx+.5)*1000）
    返回与 cells 等长的 SearchOutcome 列表；结束后恢复决策点并释放快照。
    """
    start_obs = native.observe()
    start_tick = int(start_obs.get("tick", 0))
    init_towers = _tower_rows(start_obs)
    init_hp = {eid: mh for eid, (_o, _k, _h, mh) in init_towers.items()}
    princess = princess_hp(init_towers)
    handle = native.create_snapshot()
    deadline = time.monotonic() + float(timeout_s)
    out: list[SearchOutcome] = []
    try:
        for cx, cy in cells:
            if time.monotonic() >= deadline:
                out.append(SearchOutcome((cx, cy), None, start_tick, "search_timeout"))
                continue
            try:
                native.restore(handle)
                receipt = native.queue_hand_action_at(
                    HandAction(owner=owner, hand_index=int(hand_index), x=int(cx), y=int(cy)),
                    execute_in_ticks=int(delay_ticks),
                    clamp_late=True,
                )
                if receipt.get("rejected") or receipt.get("terminalCanceled"):
                    out.append(SearchOutcome((cx, cy), None, start_tick, "queue_rejected"))
                    continue
                remaining = int(horizon)
                obs = None
                while remaining > 0:
                    if time.monotonic() >= deadline:
                        break
                    step = min(step_chunk, remaining)
                    native.step(step)
                    remaining -= step
                obs = native.observe()
                out.append(SearchOutcome(
                    (cx, cy), _score(obs, owner, init_hp, princess, material),
                    int(obs.get("tick", 0)), None))
            except Exception as exc:  # noqa: BLE001 单分支失败不拖垮整批
                out.append(SearchOutcome((cx, cy), None, start_tick, repr(exc)[:200]))
    finally:
        try:
            native.restore(handle)
        finally:
            native.release_snapshot(handle)
    return out
