"""按局配对比较两份权重的移动端法术预测，默认只使用验证局。"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import spells
from .model import Policy
from .train import (DATA_SHA, digest, evaluate, load_checkpoint, paired_intervals,
                    split, subset_tables, verify_partitions, verify_selection)


def compare(data, baseline, candidate, test=False):
    if digest(data) != DATA_SHA:
        raise ValueError("回放缓存摘要不匹配")
    with np.load(data) as cache:
        n, tags, cards = cache["n"], cache["tags"], cache["cards"].tolist()
        partitions = split(n)
        tables, ids, lengths = subset_tables(cache["z"], n, partitions[2 if test else 1], "cuda")
    table = spells.spell_mask(cards, "cuda")
    result = {"partition": "test" if test else "dev", "games": len(ids)}
    counts = {}
    for name, run in (("baseline", baseline), ("candidate", candidate)):
        verify_partitions(run, tags, partitions)
        verify_selection(run)
        state, sha = load_checkpoint(run, cards, verify_report=test)
        model = Policy.from_weights(state["weights"]).cuda()
        result[name] = {"sha256": sha}
        counts[name] = {}
        for rate in (0., 0.5, 1.):
            rows = np.zeros((len(ids), 9), dtype=np.int64)
            result[name][str(rate)] = evaluate(
                model, tables, ids, lengths, mobile_only=True, missing_rate=rate,
                spell_table=table, by_spell=rows,
            )["mobile"]
            counts[name][str(rate)] = rows[ids]
    result["delta_ci95"] = {}
    for rate, after in counts["candidate"].items():
        before = counts["baseline"][rate]
        # 法术召回与其他牌误选的分母不同，分别按整局配对重采样。
        cols = [0, 2, 4, 5, 6, 7, 8]
        limits = paired_intervals(after[:, cols], before[:, cols],
                                  names=("recall", "card", "cell", "near", "joint_near", "joint"))
        limits.update(paired_intervals(after[:, [1, 3]], before[:, [1, 3]], names=("false_positive",)))
        result["delta_ci95"][rate] = limits
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "candidate"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--test", action="store_true")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
