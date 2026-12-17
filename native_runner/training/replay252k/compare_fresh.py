"""Locked comparison of confirmed scratch models on their unused holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fresh_holdout import scratch_partition
from .model import Policy
from .train import (DATA_SHA, digest, evaluate, load_checkpoint, opponent_tasks,
                    paired_intervals, split, subset_tables, verify_partitions, verify_selection)


@torch.inference_mode()
def compare_fresh(data, salt, control, candidate):
    if digest(data) != DATA_SHA or not 0 <= salt < 2**32:
        raise ValueError("invalid offline data/salt")
    with np.load(data) as d:
        n,z,tags,cards=d["n"],d["z"],d["tags"],d["cards"].tolist()
    parts=scratch_partition(z,n,split(n),salt)
    tables, ids, lengths=subset_tables(z,n,parts[2],"cuda")

    def measure(run):
        verify_partitions(run,tags,parts)
        verify_selection(run)
        state,sha=load_checkpoint(run,cards,verify_report=False)
        recipe=state["metrics"].get("train_recipe",{})
        if state["parent_sha256"] is not None or recipe.get("fresh_holdout") != salt:
            raise ValueError("必须是同保留集的从零训练权重")
        counts=np.zeros((len(ids),4),dtype=np.int64)
        model=Policy.from_weights(state["weights"]).cuda()
        tasks=opponent_tasks(cards,state).cuda()
        m=evaluate(model,tables,ids,lengths,per_game=counts,opponent=tasks)["mobile"]
        return dict(sha256=sha, recipe=recipe, epochs=state["epochs"], mobile=m),counts[ids]
    a,x=measure(control)
    b,y=measure(candidate)
    if a["epochs"]!=b["epochs"] or a["recipe"]["seed"]!=b["recipe"]["seed"]:
        raise ValueError("对照与候选须是相同种子和轮数")
    return dict(salt=salt, holdout_games=len(ids), train_games=len(parts[0]),
                control=a, candidate=b, delta_ci95=paired_intervals(y,x))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("salt",type=int)
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    args=p.parse_args()
    print(json.dumps(compare_fresh(**vars(args)),indent=2))
