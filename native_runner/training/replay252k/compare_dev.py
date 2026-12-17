"""用相同验证局比较续训方案，单独测量新增分支对同一模型的影响。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .mode_balance import load_modes, summarize_modes
from .model import Policy
from .opponent import HORIZONS, forecast_diagnostics
from .train import (
    DATA_SHA,
    batches,
    digest,
    evaluate,
    inputs,
    load_checkpoint,
    opponent_tasks,
    paired_intervals,
    split,
    subset_tables,
    verify_partitions,
    verify_selection,
)


@torch.inference_mode()
def legacy_diagnostics(model, opponent, table, ids, lengths, forecast):
    """用旧版原始分布补算时间和条件牌种指标，保留原有测试报告格式。"""
    totals = torch.zeros(6, dtype=torch.float64, device=table.device)
    for indices, length in batches(ids, lengths, np.random.default_rng(0)):
        batch = table[torch.as_tensor(indices, device=table.device), : length + 1]
        hidden = model.encode(inputs(batch, True))
        logits = opponent.readout(hidden)[..., -3 * 124:].reshape(*hidden.shape[:2], 3, 124)
        future = opponent.targets(batch)[2]
        totals += torch.stack(forecast_diagnostics(logits.log_softmax(-1), future))
    for i, ticks in enumerate(HORIZONS):
        window = forecast[f"{ticks // 20}s"]
        window["timing_brier"] = totals[i].item() / window["labels"]
        window["conditional_card_accuracy"] = totals[3 + i].item() / window["plays"]


def compare_dev(data, control, candidate, mode_metadata=None):
    if digest(data) != DATA_SHA:
        raise ValueError("训练数据摘要不匹配")
    with np.load(data) as cache:
        n, tags, cards = cache["n"], cache["tags"], cache["cards"].tolist()
        partitions = split(n)
        tables, ids, lengths = subset_tables(cache["z"], n, partitions[1], "cuda")

    def measure(model, opponent):
        counts = np.zeros((len(ids), 4), dtype=np.int64)
        groups = np.zeros((len(ids), 2, 4), dtype=np.int64)
        metrics = evaluate(model, tables, ids, lengths, per_game=counts, opponent=opponent, by_group=groups)["mobile"]
        np.testing.assert_array_equal(groups.sum(1), counts)
        return metrics, counts[ids], groups[ids]

    report = {}
    counts = {}
    groups = {}
    for name, run in (("control", control), ("candidate", candidate)):
        verify_partitions(run, tags, partitions)
        verify_selection(run)
        state, sha = load_checkpoint(run, cards, verify_report=False)
        budget = (state["parent_sha256"], state["epochs"])
        if name == "control":
            reference = budget
        elif budget != reference:
            raise ValueError("起始权重或训练轮数不一致")
        model = Policy.from_weights(state["weights"]).cuda()
        opponent = opponent_tasks(cards, state).cuda() if "opponent" in state else None
        metrics, counts[name], groups[name] = measure(model, opponent)
        if metrics != state["metrics"]["dev"]["mobile"]:
            raise ValueError("验证指标复核不一致")
        if opponent is not None and opponent.refinement is None:
            legacy_diagnostics(model, opponent, tables[1], ids, lengths, metrics["opponent"]["forecast"])
        report[name] = dict(
            sha256=sha, epoch=state["metrics"]["epoch"], score=state["metrics"]["score"], mobile=metrics
        )
        if name == "candidate" and model.rotation is not None:
            model.rotation = None
            report["without_rotation"], counts["without_rotation"], _ = measure(model, opponent)
        elif name == "candidate" and model.placement is not None:
            model.placement = None
            report["without_memory"], counts["without_memory"], _ = measure(model, opponent)
    report["group_delta_ci95"] = {
        key: paired_intervals(groups["candidate"][:, i], groups["control"][:, i])
        for i, key in enumerate(("first", "repeat"))
    }
    report["delta_ci95"] = {
        name: paired_intervals(counts["candidate"], baseline)
        for name, baseline in counts.items() if name != "candidate"
    }
    if mode_metadata is not None:
        labels = load_modes(mode_metadata, tags)[partitions[1]]
        report["by_game_mode"] = summarize_modes(
            labels, counts["control"], counts["candidate"], paired_intervals)
    report["selected"] = min(("control", "candidate"), key=lambda name: report[name]["score"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "control", "candidate"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--mode-metadata", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_dev(args.data, args.control, args.candidate, args.mode_metadata), indent=2))
