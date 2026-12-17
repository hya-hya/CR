"""Compare completed offline candidates directly to the incumbent, on validation only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .mode_balance import load_modes, summarize_modes
from .model import Policy
from .tail_balance import first_play_counts, rare_cards
from .train import (DATA_SHA, digest, evaluate, load_checkpoint, opponent_tasks, paired_intervals,
                    split, subset_tables, verify_partitions, verify_selection)


@torch.inference_mode()
def compare_baseline(data, metadata, incumbent, candidates):
    if digest(data) != DATA_SHA:
        raise ValueError("回放缓存摘要不匹配")
    with np.load(data) as cache:
        n, tags, cards = cache["n"], cache["tags"], cache["cards"].tolist()
        partitions = split(n)
        z = cache["z"]
        tables, ids, lengths = subset_tables(z, n, partitions[1], "cuda")
        rarity = rare_cards(first_play_counts(z, n, partitions[0], len(cards) + 1))
        rarity_mask = torch.as_tensor(rarity, device="cuda")
    modes = load_modes(metadata, tags)[partitions[1]]

    def measure(run):
        verify_partitions(run, tags, partitions)
        verify_selection(run)
        state, sha = load_checkpoint(run, cards, verify_report=False)
        model = Policy.from_weights(state["weights"]).cuda()
        tasks = opponent_tasks(cards, state).cuda() if "opponent" in state else None
        counts = np.zeros((len(ids), 4), dtype=np.int64)
        groups = np.zeros((len(ids), 2, 4), dtype=np.int64)
        rarity_groups = np.zeros_like(groups)
        geometry = np.zeros_like(counts)
        m = evaluate(model, tables, ids, lengths, per_game=counts, opponent=tasks, by_group=groups,
                     rare_card_mask=rarity_mask, by_rarity=rarity_groups, by_geometry=geometry)["mobile"]
        np.testing.assert_array_equal(rarity_groups.sum(1), groups[:, 0])
        np.testing.assert_array_equal(groups.sum(1), counts)
        nll = m["card_nll"] + m["cell_nll"]
        if not np.isclose(nll, state["metrics"]["score"], atol=1e-6, rtol=0):
            raise ValueError(f"验证损失未复现: {run}")
        return {"sha256": sha, "score": nll, "mobile": m}, counts[ids], groups[ids], rarity_groups[ids], geometry[ids]

    reference, base, base_groups, base_rarity, base_geo = measure(incumbent)
    results = {}
    for run in candidates:
        result, counts, groups, ranking, geo = measure(run)
        groups_ci = {k: paired_intervals(groups[:, i], base_groups[:, i])
                     for i, k in enumerate(("first", "repeat"))}
        rarity_report = {}
        for i, name in enumerate(("rare_first", "other_first")):
            a, b = base_rarity[:, i], ranking[:, i]
            included = a[:, 0] > 0
            rarity_report[name] = {
                "plays": int(a[:, 0].sum()),
                "reference_card": a[:, 1].sum().item() / a[:, 0].sum().item(),
                "candidate_card": b[:, 1].sum().item() / b[:, 0].sum().item(),
                "paired_ci95": paired_intervals(b[included], a[included]),
            }
        mode_report = summarize_modes(modes, base, counts, paired_intervals)
        overall = paired_intervals(counts, base)
        # Exploratory promotion screen: a quality gain, not just a lower training loss.
        geo_ci = paired_intervals(geo, base_geo)
        result["placement_geometry"] = {
            name: {"reference": float(base_geo[:, i].sum() / base_geo[:, 0].sum()),
                   "candidate": float(geo[:, i].sum() / geo[:, 0].sum()), "paired_ci95": geo_ci[key]}
            for i, (name, key) in enumerate(zip(("row", "column", "manhattan_le_1"), ("card", "cell", "joint")), 1)
        }
        result.update(overall_ci95=overall, by_first_repeat_ci95=groups_ci, by_game_mode=mode_report, by_first_rarity=rarity_report)
        required = (groups_ci["first"]["card"], groups_ci["repeat"]["card"],
                    mode_report["Ranked"]["delta_ci95"]["joint"],
                    mode_report["non_ranked_combined"]["delta_ci95"]["joint"])
        result["passes_screen"] = bool(result["score"] < reference["score"] and overall["joint"][0] > 0
                                       and all(ci[0] >= -0.0025 for ci in required))
        results[str(run)] = result
    return {"incumbent": reference, "candidates": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "metadata", "incumbent"):
        p.add_argument(arg, type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(compare_baseline(**vars(args)), indent=2))
