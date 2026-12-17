"""从已核验的终极冠军分片提取速猪胜局，排除与原训练库重复的公开事件序列。"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import orjson
import pyarrow.parquet as pq

from native_runner.training.replay252k import hog26, train

MANIFEST = "98366921a3b068605dc66647201756e6bb120beecdb27a1a6041f3bcb2e017f8"


def signature(z):
    # 不依赖匿名编号、坐标或绝对起始拍。换边及整局平移也视作同一局。
    rows = z[z[:, 0] >= 2][:, [0, 1, 3]].astype('<i2')
    if not len(rows):
        return None
    rows[:, 1] = rows[:, 1] == rows[0, 1]
    rows[:, 2] -= rows[0, 2]
    return hashlib.sha256(rows.tobytes()).digest()


def base(key):
    return key.removesuffix("-ev1").removesuffix("-hero")


def parse(payload, vocab):
    game = payload["battle"]
    if game["result"] == "draw":
        return "draw"
    side = {"victory": "team", "defeat": "opponent"}[game["result"]]
    player = game[side]["players"][0]
    deck = [base(c["card_key"]) for c in player["deck"]]
    if (sorted(deck) != sorted(hog26.DECK) or player["tower_card"]["card_key"] != "tower-princess"):
        return "other_deck"
    rows = []
    for event in sorted(payload["events"], key=lambda e: (e["replay_tick_20hz"], e["source_index"])):
        if event["kind"] != "play_card":
            continue
        key = base(event["card_key"])
        own = event["side"] == side
        cell = event["coordinates"]["grid_cell_floor"]
        tick, x, y = event["replay_tick_20hz"], cell["x"], cell["y"]
        if key not in vocab or own and key not in deck:
            return "unsupported_card"
        if not (0 <= tick <= 6000 and 0 <= x < 18 and 0 <= y < 32):
            return "outside"
        pos = 1 + x + 18*y
        rows.append((vocab[key], 2 if own else 1, 577-pos if side == "team" else pos, tick))
    if not 1 <= len(rows) < 288 or not any(r[:2] == (vocab["hog-rider"], 2) for r in rows):
        return "incomplete"
    return np.asarray(rows, np.int16)


def prepare(root, data, out):
    paths = root / 'files.json'
    if train.digest(paths) != MANIFEST or train.digest(data) != train.DATA_SHA:
        raise ValueError("回放来源不符")
    with np.load(data) as cache:
        z, n, cards = cache["z"], cache["n"], cache["cards"].tolist()
        seen = {signature(z[i:i+k]) for i, k in zip(n.cumsum()-n, n, strict=True)}
        old_tags = set(cache["tags"])
    vocab = {key: i+1 for i, key in enumerate(cards)}
    counts, rows, tags, visited = Counter(), [], [], set()
    for item in orjson.loads(paths.read_bytes()):
        path = root / item["path"]
        if train.digest(path) != item["lfs"]["oid"]:
            raise ValueError(f"分片摘要不一致 {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for r in batch.to_pylist():
                if (r["ranked_league"], r["battle_type"], r["game_mode"]) != (
                        "Ultimate Champion", "pathOfLegend", "Ranked"):
                    continue
                tag = r["replay_tag"]
                if tag in visited:
                    raise ValueError("重复回放编号")
                visited.add(tag)
                raw = r["payload_json"]
                if '"hog-rider"' not in raw:
                    counts["other_deck"] += 1
                    continue
                p = orjson.loads(raw)
                if (r["result"] != p["battle"]["result"] or tag != p["source"]["replay_tag"]
                        or len(p["events"]) != r["event_count"] or p["collection_battle"]["league"] != r["ranked_league"]):
                    raise ValueError("分片与原始对局矛盾")
                events = parse(p, vocab)
                if isinstance(events, str):
                    counts[events] += 1
                    continue
                key = signature(events)
                if key in seen or tag in old_tags:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                tags.append(tag)
                rows.append(events)
    if len(visited) != 119539 or not rows:
        raise ValueError("终极冠军回放缺失")
    # 按公开事件摘要划分整局，保留十分之一，只在模型确定后评估。
    holdout = np.array([int.from_bytes(signature(r)[:8], 'big') % 10 == 0 for r in rows])
    n = np.array(list(map(len, rows)))
    z = np.concatenate(rows)
    with out.open("xb") as f:
        np.savez(f, z=z, n=n, tags=tags, test=holdout, cards=cards)
    print(dict(total=len(visited), **counts, train=int((~holdout).sum()), test=int(holdout.sum()),
               sha256=train.digest(out)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(Path("artifacts/ladder16/il1115"), Path("artifacts/replay252k/data.npz"), parser.parse_args().out)
