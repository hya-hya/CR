"""在固定验证分区复算可用的本仓全卡组与速猪候选，测试指标不参与排序。"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import neural, train as t


def rank(data, roots, output):
    if t.digest(data) != t.DATA_SHA:
        raise ValueError("训练缓存摘要不符")
    with np.load(data) as archive:
        tags, cards, z, n = (archive[k] for k in ("tags", "cards", "z", "n"))
    cards = cards.tolist()
    partitions = t.split(n)
    dev = partitions[1]
    sides = t.hog26.winning_sides(tags, cards, z, n)[np.sort(dev)]
    tables, ids, lengths = t.subset_tables(z, n, dev, "cuda")
    results = []
    for root in roots:
        for path in sorted(root.glob("*/best.pt")):
            run = path.parent
            state, sha = t.load_checkpoint(run, cards, verify_report=False)
            if state["metrics"].get("train_recipe", {}).get("fresh_holdout") is not None:
                continue
            if not neural.eligible_opponent(state) or not (run / "train.txt").is_file():
                continue
            t.verify_selection(run)
            t.verify_partitions(run, tags, partitions)
            model = t.Policy.from_weights(state["weights"]).cuda().eval()
            specialist = state["metrics"].get("train_recipe", {}).get("hog26_only", False)
            if specialist:
                metrics = t.evaluate_hog26(model, tables, ids, lengths, sides)["metrics"]
            else:
                metrics = {name: t.evaluate(model, tables, ids, lengths, mobile_only=True,
                                             missing_rate=rate)["mobile"] for name, rate in t.MOBILE_SCENARIOS.items()}
            row = dict(path=str(run.resolve()), sha256=sha, role="hog" if specialist else "general",
                       joint=t.mobile_joint(metrics), loss=metrics["mobile"]["card_nll"] + metrics["mobile"]["cell_nll"],
                       scores={key: metrics[key]["joint"] for key in t.MOBILE_SCENARIOS})
            results.append(row)
            print(len(results), run.name, row["joint"], flush=True)
    if {r["role"] for r in results} != {"general", "hog"}:
        raise ValueError("缺少全卡组或速猪专精候选")
    with output.open("x") as f:
        json.dump(dict(data_sha256=t.DATA_SHA, candidates=results), f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    rank(args.data, args.roots, args.output)
