"""抽取自训父模型与冻结对手交叉训练时的胜局，不接触验收日志。"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import zstandard

from native_runner.training.replay252k import arena_runtime, duel, train, volume
from native_runner.royaleapi_replay import resolve_native_card


def extract(path, vocab, game):
    arena_runtime.verify_trace(path, game)
    evidence = game["native"]
    data = path.with_name(path.name+".arena")/"traces"/evidence["trace"]
    raw = zstandard.ZstdDecompressor().decompress(data.read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["jsonl_sha256"]:
        raise ValueError("训练轨迹摘要不符")
    owner = game["hog_owner"]
    events, rows = [], []
    towers, maximum = {}, [0]*6
    past = deque(maxlen=13)
    pending = {}
    tick = None
    for line in raw.splitlines():
        item = orjson.loads(line)
        if item["type"] == "state":
            b = item["frame"]["ordinary"]
            if not b["ok"] or b["truncated"] or b["returned"] != b["count"]:
                raise ValueError("缺少完整原生战场")
            if b["tick"] == tick:
                continue
            if pending:
                for side, receipt in sorted(pending.items()):
                    if receipt["deckSlot"] in [r["deckSlot"] for r in b["players"][side]["hand"]]:
                        raise ValueError("出牌未轮转")
                    events.append(receipt["event"])
                pending.clear()
            tick = b["tick"]
            if tick >= min(game["ticks"], 6000):
                break
            hp, forces = [0]*6, [0]*32
            for obj in b["objects"]:
                if obj.get("null"):
                    continue
                oid, side = obj["nativeObjectId"], obj["owner"]
                x, y = obj["x"], obj["y"]
                if owner == 0:
                    x, y = 18000-x, 32000-y
                if not tick and obj["cardId"] == -1:
                    index = int(side != owner)*3 + [9000, 3500, 14500].index(x)
                    towers[oid] = index
                    maximum[index] = obj["maxHp"]
                if oid in towers:
                    hp[towers[oid]] = max(obj["hp"], 0)
                elif side in (0, 1) and (obj["hp"] or 0) > 0 and (obj["maxHp"] or 0) > 0:
                    region = int(side != owner)*8 + (x >= 9000)*4 + min(max(y//8000, 0), 3)
                    forces[region*2] += 1
                    forces[region*2+1] += obj["hp"]
            if not tick:
                if len(towers) != 6 or min(maximum) <= 0:
                    raise ValueError("缺失初始塔")
                continue
            past.append(forces)
            us = b["players"][owner]
            hand, legal = [0]*4, [0]*4
            water = us["elixirRaw"]
            for r in us["hand"]:
                c = vocab[r["cardId"]]
                hand[r["handIndex"]] = c
                if r["cost"]*10000 <= water:
                    legal[r["handIndex"]] = c
            row = [len(events), water, *legal, 0, 0, tick, tick-(events[-1][3] if events else 0),
                   *hand, *hp, *maximum, *forces, *past[0]]
            if any(legal):
                rows.append(row)
        if item["type"] == "action":
            r = item["receipt"]
            side = r["owner"]
            _, card, x, y, *_ = item["fields"]
            if side in pending or r["queuedTick"] != tick or r["executeTick"] != tick+1 or card != r["cardId"]:
                raise ValueError("出牌证据矛盾")
            cell = y//1000*18 + x//1000
            if owner == 0:
                cell = 575-cell
            if side == owner:
                if row is not rows[-1] or vocab[card] not in legal:
                    raise ValueError("胜局动作不在当前手牌")
                row[6:8] = [vocab[card], cell]
            pending[side] = dict(r, event=[vocab[card], 1+int(owner == side), (cell+1)*int(side==owner), tick+1])
    if pending or len(events) != game["executed"] or sum(r[6]>0 for r in rows) != game["plays"][owner]:
        raise ValueError("自训胜局出牌数量不一致")
    return rows, events


def prepare(parent, dest):
    train.verify_selection(parent)
    with np.load('artifacts/replay252k/data.npz') as a:
        cards = a["cards"].tolist()
    state, sha = train.load_checkpoint(parent, cards)
    vocab = {resolve_native_card(k).card_id:i+2 for i,k in enumerate(cards[1:])}
    journal = state["metrics"]["duels"]["journal"]
    games = list(volume.read(parent, journal, "duel-1.jsonl.gz"))
    if len(games) != 500 or any(tuple(g["deck"]) != duel.HOG for g in games):
        raise ValueError("仅使用父模型同卡组训练对局")
    winners = [g for g in games if g["result"][g["hog_owner"]] == 1]
    info, events = [], []
    for i, game in enumerate(winners):
        rows, z = extract(parent, vocab, game)
        info.extend([[i, *r] for r in rows])
        events.append(z)
    with dest.open("xb") as f:
        np.savez(f, parent=sha, journal=journal["sha256"], info=np.array(info, np.int32),
                 z=np.vstack(events).astype(np.int16), n=np.array(list(map(len, events))))
    print(json.dumps(dict(games=len(winners), rows=len(info), sha256=train.digest(dest))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.parent, args.out)
