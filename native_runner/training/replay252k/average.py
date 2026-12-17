"""验证同一来源的续训权重和起始权重的等权平均。只使用验证集决定是否保留。"""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .model import Policy
from .train import (
    DATA_SHA, digest, evaluate, load_checkpoint, opponent_tasks, split, subset_tables,
    verify_partitions, verify_selection,
)


def midpoint(parent, child):
    if parent.keys() != child.keys():
        raise ValueError("平均权重要求模型结构一致")
    result = {}
    for key, value in child.items():
        before = parent[key]
        if value.shape != before.shape or value.dtype != before.dtype or not value.is_floating_point():
            raise ValueError(f"无法平均参数 {key}")
        result[key] = torch.lerp(value, before, 0.5)
        if not torch.isfinite(result[key]).all():
            raise ValueError(f"参数 {key} 出现非有限值")
    return result


@torch.inference_mode()
def average(data, parent, child, out):
    if out.exists() or digest(data) != DATA_SHA:
        raise ValueError("输出目录已存在或数据摘要有误")
    with np.load(data) as cache:
        n, tags, cards = cache["n"], cache["tags"], cache["cards"].tolist()
        partitions = split(n)
        tables, ids, lengths = subset_tables(cache["z"], n, partitions[1], "cuda")
    for run in (parent, child):
        verify_partitions(run, tags, partitions)
        verify_selection(run)
    initial, source_sha = load_checkpoint(parent, cards)
    state, child_sha = load_checkpoint(child, cards, verify_report=False)
    if state["parent_sha256"] != source_sha or state["opponent_recipe"] != initial["opponent_recipe"]:
        raise ValueError("起始权重或对手监督配方不匹配")
    for key in ("weights", "opponent"):
        state[key] = midpoint(initial[key], state[key])
    model = Policy.from_weights(state["weights"]).cuda()
    tasks = opponent_tasks(cards, state).cuda()
    metrics = evaluate(model, tables, ids, lengths, opponent=tasks)
    score = metrics["mobile"]["card_nll"] + metrics["mobile"]["cell_nll"]
    info = dict(parent=source_sha, child=child_sha, parent_score=initial["metrics"]["score"],
                child_score=state["metrics"]["score"], fraction=0.5)
    print(json.dumps(dict(score=score, sources=info, mobile=metrics["mobile"])), flush=True)
    if not math.isfinite(score) or score >= min(info["parent_score"], info["child_score"]):
        raise ValueError("平均权重未同时优于起始权重和续训权重")
    # 保留完整训练日志，平均模型的验证结果独立保存，不冒充额外训练轮次。
    state["metrics"] = dict(epoch=state["metrics"]["epoch"], dev=metrics, score=score, average=info)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        for name in ("train.txt", "dev.txt", "test.txt", "metrics.jsonl"):
            (stage / name).write_bytes((child / name).read_bytes())
        torch.save(state, stage / "best.pt")
        selection = dict(sha256=digest(stage / "best.pt"), score=score, epochs=state["epochs"], average=info)
        (stage / "selection.json").write_text(json.dumps(selection, indent=2))
        verify_selection(stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "parent", "child", "out"):
        parser.add_argument(arg, type=Path)
    average(**vars(parser.parse_args()))
