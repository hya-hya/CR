"""从历史训练用的 FL16 自博弈原始内存中提取出牌前局势，排除评测局。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path

import numpy as np
import orjson
import zstandard

from native_runner.training.replay252k import arena_runtime, duel, train, volume
from tools.verify_ppo_fl16 import _frame, _orders, require


def board(raw, owner, bound):
    hp, forces = [0] * 6, [0] * 32
    seen = set()
    for obj in raw["objects"]:
        if obj.get("null"):
            continue
        other = obj["owner"]
        if other not in (0, 1):
            continue
        x, y = obj["x"], obj["y"]
        if not owner:
            x, y = 18000-x, 32000-y
        enemy = int(other != owner)
        slot = {9000: 0, 3500: 1, 14500: 2}.get(x)
        if slot is not None and obj["cardId"] == -1 and y == ((29000, 25500), (3000, 6500))[enemy][int(slot > 0)]:
            j = enemy * 3 + slot
            ident = obj["nativeObjectId"], obj["maxHp"]
            if raw["tick"] == 0:
                bound[j] = ident
            require(j not in seen and bound[j] == ident and ident[0] and ident[1] > 0, "原生塔身份不符")
            seen.add(j)
            hp[j] = max(0, obj["hp"])
        elif (obj["hp"] or 0) > 0 and (obj["maxHp"] or 0) > 0:
            k = 2 * (enemy * 8 + (x >= 9000) * 4 + min(3, max(0, y // 8000)))
            forces[k] += 1
            forces[k+1] += obj["hp"]
    require(len(bound) == 6 and all(
        (3 if not hp[k] else int(not hp[k+1])+int(not hp[k+2])) == raw["crownsRaw"][side]
        for k, side in ((0, 1-owner), (3, owner))), "塔血与皇冠记录冲突")
    return hp, forces


def extract(args):
    root, game, ids = args
    n = game["native"]
    arena_runtime.verify_trace(root, game)
    blob = zstandard.ZstdDecompressor().decompress(
        (root.with_name(root.name+".arena") / "traces" / n["trace"]).read_bytes())
    require(hashlib.sha256(blob).hexdigest() == n["jsonl_sha256"], "内存记录摘要不符")
    rows = map(orjson.loads, blob.splitlines())
    header = next(rows)
    require(header["type"] == "configure" and header["seed"] == game["seed"] and
            header["match_sha256"] == n["match_sha256"], "开局记录不一致")
    first = _frame(next(rows), n, 0)
    bound = [{}, {}]
    for o in (0, 1):
        require(tuple(c["cardId"] for c in first["players"][o]["deck"]) == duel.HOG, "不是基础速猪训练局")
        board(first, o, bound[o])
    raw = _frame(next(rows), n, 130)
    history, features, executed, rejected = [[], []], [[], []], [0, 0], [0, 0]
    recent = [[], []]
    last = 0
    while raw["tick"] < game["ticks"]:
        tick = raw["tick"]
        orders = []
        row = next(rows)
        while row["type"] == "action":
            orders.append(row)
            row = next(rows)
        after = _frame(row, n, min(tick+5, game["ticks"]))
        _, drops, abilities = _orders(orders, raw, after, executed, rejected)
        require(drops == len(orders) and not abilities, "出牌未核实扣水")
        for o in (0, 1):
            hp, forces = board(raw, o, bound[o])
            recent[o].append(forces)
            for action in orders:
                if action["receipt"]["owner"] != o:
                    continue
                p = raw["players"][o]
                hand, available = [0]*4, [0]*4
                for c in p["hand"]:
                    j = c["handIndex"]
                    hand[j] = ids[c["cardId"]]
                    if c["cost"] * 10000 <= p["elixirRaw"]:
                        available[j] = hand[j]
                maximum = [bound[o][j][1] for j in range(6)]
                features[o].append([len(history[o]), p["elixirRaw"], *available, tick, tick-last,
                                    *hand, *hp, *maximum, *forces, *recent[o][max(0, len(recent[o])-13)]])
        for action in orders:
            _, card, x, y, *_ = action["fields"]
            require(x % 1000 == y % 1000 == 500, "速猪部署不是格心")
            for o in (0, 1):
                own = action["receipt"]["owner"] == o
                cell = 1+x//1000+18*(y//1000)
                history[o].append([ids[card], 2 if own else 1, (cell if o else 577-cell) if own else 0, tick+1])
            last = tick+1
        raw = after
    require(_frame(next(rows), n, game["ticks"]) == raw, "终局复读不一致")
    end = next(rows)
    require(end["type"] == "verified" and end["status"]["worldResultRaw"] == n["result_raw"]
            and end["status"]["finalized"] and next(rows, None) is None and executed == game["plays"]
            and not any(rejected) and sum(executed) == game["executed"], "原生终局或出牌计数不符")
    return [(np.asarray(history[o], np.int32), np.asarray(features[o], np.int32),
             0 if n["result_raw"] < 0 else (1 if n["result_raw"] == o else -1)) for o in (0, 1)]


def prepare(root, data, output, cycles):
    require(train.digest(data) == train.DATA_SHA, "词表缓存发生变化")
    with np.load(data) as f:
        cards = f["cards"].tolist()
    ids = dict(zip(duel.HOG, (cards.index(k)+1 for k in duel.DECK), strict=True))
    games, inputs = [], {}
    for cycle in cycles:
        path = root / f"ppo-{cycle}.jsonl.gz"
        rows = list(map(orjson.loads, gzip.open(path)))
        require(len(rows) == volume.ARENA_GAMES, "原始训练批次不完整")
        inputs[path.name] = train.digest(path)
        games.extend(rows)
    require(len({g["native"]["trace"] for g in games}) == len(games), "原生训练局重复")
    lanes = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for pair in pool.map(extract, ((root, g, ids) for g in games), chunksize=4):
            lanes.extend(pair)
            if len(lanes) % 512 == 0:
                print("已核验", len(lanes)//2, "局", flush=True)
    history, features, results = zip(*lanes, strict=True)
    with output.open("xb") as f:
        np.savez_compressed(f, z=np.concatenate(history), n=list(map(len, history)), info=np.concatenate(features),
                            lengths=list(map(len, features)), outcomes=results, cards=cards,
                            seeds=[g["seed"] for g in games], sources=orjson.dumps(inputs).decode())
    print(output, train.digest(output), sum(map(len, features)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("cycles", nargs="+", type=int)
    prepare(**vars(parser.parse_args()))
