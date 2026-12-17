"""从本地回放提取八张基础牌完全相同的公主塔速猪胜局。"""

import argparse
import hashlib
import json
from pathlib import Path

from .hog26 import DECK, VARIANT_RECIPE


def extract(tag, payload):
    battle = payload["battle"]
    side = {"victory": "team", "defeat": "opponent"}.get(battle["result"])
    if not side or any(len(battle[key]["players"]) != 1 for key in ("team", "opponent")):
        return None
    player = battle[side]["players"][0]
    deck = sorted(c["card_key"] for c in player["deck"])
    base = {c.removesuffix("-ev1").removesuffix("-hero") for c in deck}
    if len(deck) != 8 or base != set(DECK) or player["tower_card"]["card_key"] != "tower-princess":
        return None
    ticks = sorted(e["replay_tick_20hz"] for e in payload["events"]
                   if e.get("side") == side and e.get("kind") == "play_card" and e.get("card_key") == "hog-rider")
    if ticks:
        return [tag, side, deck, "tower-princess", ticks]


def build(root, output):
    import orjson
    import pyarrow.parquet as pq

    rows = []
    for path in sorted(root.glob("part-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(128, columns=["replay_tag", "payload_json"]):
            for tag, raw in zip(*[column.to_pylist() for column in batch.columns], strict=True):
                if all(key in raw for key in DECK):
                    row = extract(tag, orjson.loads(raw))
                    if row:
                        rows.append(row)
    raw = json.dumps(sorted(rows), separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != VARIANT_RECIPE["variants_sha256"]:
        raise ValueError("速猪形态清单与固定数据集不一致")
    with output.open("xb") as file:
        file.write(raw)
    print(f"已核验 {len(rows)} 场速猪胜局，含留出分区")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
