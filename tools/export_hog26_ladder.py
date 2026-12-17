"""从 IL_Replay_1115 导出终极冠军全部经典 2.6 速猪对局及逐侧索引。"""
import csv
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tools.kaggle_ladder import REV, ROOT, SOURCE, deck, digest, loads, save

BASE = set("cannon fireball hog-rider ice-golem ice-spirit musketeer skeletons the-log".split())
STANDARD = (*sorted("cannon-ev1 fireball hog-rider ice-golem ice-spirit musketeer-hero skeletons-ev1 the-log".split()), "tower-princess")


def matches(cards):
    return {key.removesuffix("-hero").removesuffix("-ev1") for key in cards[:8]} == BASE


def export(folder: Path):
    files = json.loads((folder / "files.json").read_bytes())
    if len(files) != 32 or {f["path"] for f in files} != {f"replays/part-{i:06}.parquet" for i in range(32)}:
        raise ValueError("源分片清单不完整")
    tables, sides, seen = [], [], set()
    events = 0
    for f in files:
        path = folder / f["path"]
        if digest(path) != f["lfs"]["oid"]:
            raise ValueError(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            indices = []
            for i, row in enumerate(batch.to_pylist()):
                if row["ranked_league"] != "Ultimate Champion":
                    continue
                tag = row["replay_tag"]
                if tag in seen or (row["battle_type"], row["game_mode"]) != ("pathOfLegend", "Ranked"):
                    raise ValueError(tag)
                seen.add(tag)
                raw = row["payload_json"]
                if "hog-rider" not in raw:
                    continue
                payload = loads(raw)
                battle = payload["battle"]
                if (payload["source"]["replay_tag"] != tag or battle["result"] != row["result"]
                        or len(payload["events"]) != row["event_count"]):
                    raise ValueError(tag)
                for side in ("team", "opponent"):
                    cards = deck(battle[side])
                    if not matches(cards):
                        continue
                    result = row["result"]
                    if side == "opponent":
                        result = {"victory": "defeat", "defeat": "victory", "draw": "draw"}[result]
                    sides.append((tag, side, result, cards == STANDARD, *cards))
                    if not indices or indices[-1] != i:
                        indices.append(i)
                        events += row["event_count"]
            if indices:
                tables.append(pa.Table.from_batches([batch.take(indices)]))
    if len(seen) != 119539 or not tables:
        raise ValueError("终极冠军场次或导出结果异常")
    table = pa.concat_tables(tables)
    out = folder / "hog26"
    out.mkdir(exist_ok=True)
    pq.write_table(table, out / "matches.parquet", compression="zstd")
    with (out / "sides.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["replay_tag", "side", "result", "repo_standard",
                         *[f"card_{i}" for i in range(8)], "tower"])
        writer.writerows(sides)
    totals = Counter(s[2] for s in sides)
    summary = dict(source=SOURCE, revision=REV, client_verified_per_match=False,
                   period_utc=["2026-11-04", "2026-11-15"], league="Ultimate Champion",
                   total_scanned=len(seen), matches=len(table), events=events,
                   sides=len(sides), mirror_matches=len(sides)-len(table),
                   variants=len({s[4:] for s in sides}), results=totals,
                   standard_results=Counter(s[2] for s in sides if s[3]),
                   sha256={name: digest(out / name) for name in ("matches.parquet", "sides.csv")})
    save(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    export(ROOT / "il1115")
