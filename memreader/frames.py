"""把引擎原始观测帧归一化为训练使用的战局帧。"""

from __future__ import annotations

KING_X, KING_Y = 9000, (3000, 29000)
PRINCESS_X, PRINCESS_Y = (3500, 14500), (6500, 25500)


def phase_of(tick: int) -> str:
    if tick < 2400:
        return "1x"
    if tick < 4800:
        return "2x"
    return "3x"


def period_of(tick: int) -> str:
    if tick < 3600:
        return "regular"
    if tick < 6000:
        return "overtime"
    return "tiebreak"


def resolve_us(frame: dict) -> int | None:
    """我方 owner = identity.accountId == world+0x2e0/0x2e4（权威口径）。读不出/对不上 = None。"""
    hi, lo = frame.get("myAcctHigh"), frame.get("myAcctLow")
    if not isinstance(hi, int) or not isinstance(lo, int):
        return None
    if hi <= 0 and lo <= 0:
        return None
    for p in frame.get("players") or []:
        if (p.get("accountIdHigh") == hi and p.get("accountIdLow") == lo):
            return p.get("owner")
    return None


def _tower_kind(x: int, y: int) -> str | None:
    if x == KING_X and y in KING_Y:
        return "king"
    if x in PRINCESS_X and y in PRINCESS_Y:
        return "princess_left" if x == PRINCESS_X[0] else "princess_right"
    return None


def normalize_frame(frame: dict) -> dict:
    """引擎原始帧 → 归一化战局帧。

    事件行（含 "event" 键）原样加 type=event 透传；帧行转 type=state。
    """
    if "event" in frame:
        return {"type": "event", **frame}
    if not frame.get("ok"):
        return {"type": "event", "event": "bad_frame",
                "error": frame.get("error"), "t_ms": frame.get("t_ms")}

    us = resolve_us(frame)
    tick = int(frame["tick"]) if frame.get("tick") is not None else -1
    out: dict = {
        "type": "state",
        "seq": frame.get("seq"),
        "tick": tick,
        "time_s": round(tick / 20.0, 2) if tick >= 0 else None,
        "phase": phase_of(tick) if tick >= 0 else None,
        "period": period_of(tick) if tick >= 0 else None,
        "t_ms": frame.get("t_ms"),
        "world": frame.get("world"),
        "manager": frame.get("manager"),
        "us": us,
        "finalized": bool(frame.get("finalized")),
        "winner": frame.get("winner"),
        "myAcct": [frame.get("myAcctHigh"), frame.get("myAcctLow")],
        # manager+0xa0 服务器下发种子——复现时灌回 match.rndSeed
        # 对齐召唤物散布/索敌随机序列（混沌发散的最大残留源）
        "rndSeed": frame.get("rndSeed"),
    }

    # 玩家：按 owner 存 p0/p1；us 判定后补 us/foe 别名
    players: dict[str, dict] = {}
    for p in frame.get("players") or []:
        owner = p.get("owner")
        hand = [h.get("cardId") for h in (p.get("hand") or [])
                if isinstance(h.get("cardId"), int)]
        nxt = p.get("nextCard") or {}
        players[f"p{owner}"] = {
            "owner": owner,
            "elixir": p.get("elixir"),
            "hand": hand,
            "next_card": nxt.get("cardId"),
            "cycle": [c.get("cardId") for c in (p.get("cycle") or [])],
            "deck": [d.get("cardId") for d in (p.get("deck") or [])],
            "deck_lvl": [d.get("level") for d in (p.get("deck") or [])],
            "account": [p.get("accountIdHigh"), p.get("accountIdLow")],
            "predA": p.get("predA"), "predB": p.get("predB"),
            "predHex": p.get("predHex"),
        }
    if us is not None:
        players["us"] = players.get(f"p{us}")
        players["foe"] = players.get(f"p{1 - us}")
    out["players"] = players

    # 实体：cardId==-1 且落在塔锚位 = 塔；其余正 cardId = 单位/建筑
    towers: list[dict] = []
    entities: list[dict] = []
    for e in frame.get("objects") or []:
        if e.get("null"):
            continue
        card = e.get("cardId")
        owner = e.get("owner")
        side = None
        if us is not None and owner in (0, 1):
            side = "us" if owner == us else "foe"
        rec = {
            "oid": e.get("nativeObjectId"),
            "owner": owner,
            "side": side,
            "cardId": card,
            "x": e.get("x"), "y": e.get("y"),
            "tx": e.get("targetX"), "ty": e.get("targetY"),
            "hp": e.get("hp"), "maxHp": e.get("maxHp"),
            "shield": e.get("shield"),
        }
        if card == -1:
            kind = _tower_kind(int(e.get("x") or 0), int(e.get("y") or 0))
            if kind:
                rec["kind"] = kind
                rec["alive"] = bool(rec["hp"] and rec["hp"] > 0)
                towers.append(rec)
                continue
        if isinstance(card, int) and card > 0:
            entities.append(rec)
    out["towers"] = towers
    out["entities"] = entities

    # 冠数：采集端已按塔存亡推出 crownsRaw[owner0, owner1]
    cr = frame.get("crownsRaw") or [0, 0]
    out["crowns"] = {"p0": int(cr[0]), "p1": int(cr[1])}
    if us is not None:
        out["crowns"]["us"] = out["crowns"][f"p{us}"]
        out["crowns"]["foe"] = out["crowns"][f"p{1 - us}"]

    # 命令队列前瞻：acct != 我方 = 敌方已排入未落地的出牌（提前 2-21t 先知）
    my_hi, my_lo = frame.get("myAcctHigh"), frame.get("myAcctLow")
    queue: list[dict] = []
    for c in frame.get("commands") or []:
        card = c.get("cardId")
        own_cmd = (c.get("acctHi") == my_hi and c.get("acctLo") == my_lo)
        rec = {
            "cardId": card,
            "owner_side": ("us" if own_cmd else "foe") if us is not None
                          else ("us" if own_cmd else "?"),
            "issue_tick": c.get("issue"),
            "due_tick": c.get("due"),
            "land_tick": c.get("land"),
            "px": c.get("px"), "py": c.get("py"),
            "sid": c.get("sid"), "cobj": c.get("cobj"),
            "pd": c.get("pd"),
            "eta_s": (round((c["land"] - tick) / 20.0, 2)
                      if isinstance(c.get("land"), int) and tick >= 0 else None),
        }
        if not isinstance(card, int) or card <= 0:
            continue
        queue.append(rec)
    out["queue"] = queue
    out["queue_all"] = [  # 含 cardId 未解析的命令（复现取证需要全量）
        c for c in (frame.get("commands") or [])]
    out["enemy_queue"] = [q for q in queue if q["owner_side"] == "foe"]
    return out
