"""在同一批留出局和相同的己方坐标缺失位置上配对比较模型。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import Policy
from .train import (
    DATA_SHA, MOBILE_SCENARIOS, digest, evaluate, load_checkpoint, opponent_tasks, paired_intervals,
    split, subset_tables, verify_partitions, verify_selection,
)


@torch.inference_mode()
def compare_missing(data, runs, *, test=False):
    if digest(data) != DATA_SHA:
        raise ValueError("回放缓存摘要不匹配")
    with np.load(data) as cache:
        n, tags, cards = cache["n"], cache["tags"], cache["cards"].tolist()
        partitions = split(n)
        tables, ids, lengths = subset_tables(cache["z"], n, partitions[2 if test else 1], "cuda")

    report = {}
    references = {}
    for run in runs:
        verify_partitions(run, tags, partitions)
        verify_selection(run)
        state, sha = load_checkpoint(run, cards, verify_report=test)
        expected = state["metrics"]["score"]
        if test:
            standard = json.loads((run / "test.json").read_text())["best"]["test"]["mobile"]
            expected = standard["card_nll"] + standard["cell_nll"]
        model = Policy.from_weights(state["weights"]).cuda()
        tasks = opponent_tasks(cards, state).cuda()
        results = {}
        combined = np.zeros((len(ids), 4), dtype=np.int64)
        for name, rate in MOBILE_SCENARIOS.items():
            counts = np.zeros((len(ids), 4), dtype=np.int64)
            metrics = evaluate(model, tables, ids, lengths, per_game=counts,
                               opponent=tasks, missing_rate=rate, mobile_only=True)["mobile"]
            score = metrics["card_nll"] + metrics["cell_nll"]
            if rate == 0 and not np.isclose(score, expected, atol=1e-6, rtol=0):
                raise ValueError(f"{run} 未复现标准分数")
            combined += counts[ids]
            saved = state["metrics"]["dev"].get(name)
            if not test and saved is not None:
                for key in ("card_nll", "cell_nll", "card", "cell", "joint"):
                    if not np.isclose(metrics[key], saved[key], atol=1e-6, rtol=0):
                        raise ValueError(f"{run} 未复现遮蔽验证指标 {key}")
            row = {"score": score, "mobile": metrics}
            if rate in references:
                row["delta_ci95"] = paired_intervals(counts[ids], references[rate])
            else:
                references[rate] = counts[ids]
            results[rate] = row
        # 先按局合并，再重采样，四种遮蔽下同一局的决策始终一起抽取。
        summary = {"joint": float(combined[:, 3].sum() / combined[:, 0].sum())}
        if "combined" in references:
            summary["delta_ci95"] = paired_intervals(combined, references["combined"])
        else:
            references["combined"] = combined
        report[str(run)] = {"sha256": sha, "missing": results, "combined": summary}
    return {"reference": str(runs[0]), ("test" if test else "validation"): report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--test", action="store_true", help="只复核已完成测试的模型")
    args = parser.parse_args()
    print(json.dumps(compare_missing(args.data, [args.reference, *args.candidates], test=args.test), indent=2))
