"""核验单轮速猪训练及独立天梯对战。天梯沿用原门槛，同卡组对旧最强速猪要求至少八成。"""

import argparse
import io
import json
from pathlib import Path

import torch

from native_runner.training.replay252k import ladder, train, volume
from tools.evaluate_hog26_tactics import evaluate
from tools.verify_replay252k_progress import audit


def verify(data, parent, general, run, evaluation, *, mirror=False):
    recipes = (ladder.MIRROR, ladder.LEGACY_MIRROR) if mirror else (ladder.RECIPE, ladder.LEGACY_RECIPE)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    recipe = checkpoint.get("ladder")
    if (recipe not in recipes or checkpoint["epochs"] != 1
            or train.digest(parent / "best.pt") != checkpoint["parent_sha256"]
            or train.digest(general / "best.pt") != checkpoint["general_sha256"]):
        raise ValueError("父模型、训练轮次或冻结对手不符")
    training = audit(run)
    meta = checkpoint["metrics"]
    target = training["target_per_stage"]
    raw = (run / "arena-progress.pt").read_bytes()
    saved = torch.load(io.BytesIO(raw[32:]), map_location="cpu", weights_only=True)
    if (saved["key"]["identity"]["parent_sha256"] != checkpoint["parent_sha256"]
            or saved["key"]["identity"]["players"]["general"] != checkpoint["general_sha256"]
            or saved["key"]["identity"]["ladder"] != recipe):
        raise ValueError("博弈断点的训练来源发生变化")
    for src, dest in (("model", "weights"), ("heads", "rl_heads")):
        values = saved["modules"][src]
        if (values.keys() != checkpoint[dest].keys()
                or any(not torch.equal(value, checkpoint[dest][k]) for k, value in values.items())):
            raise ValueError("最终权重与已提交的博弈参数不符")
    stages = {}
    for key, tag in (("reinforcement", "ppo"), ("duels", "duel")):
        stage = training["stages"][tag]
        row = meta[key]
        journal = saved["stages"][tag + "-1.jsonl.gz"]
        if (stage["games"] != target or stage["rejected"] or row["journal"] != journal["report"]
                or row["batches"] != journal["counters"]["batches"] or stage["optimizer_steps"] != row["steps"]):
            raise ValueError("训练轨迹、学习批次或场数不符")
        stages[tag] = dict(stage, decisions=row["decisions"], hog_wins=row["hog_wins"], draws=row["draws"],
                           hog_win_rate=row["hog_wins"] / target)
    # 此调用重新核对选轮、测试摘要、分区、原生排程、双边执行与全部冻结权重。
    match = json.loads((evaluation / "result.json").read_text())
    seed = match["seed"] if mirror else recipe["evaluation_seed"]
    test = evaluate(data, general, run, evaluation, seed, top=not mirror, mirror=mirror, verify=True)
    if (match["runtime"] != training["runtime"] or match["runtime"] != meta["reinforcement"]["runtime"]
            or match["players"]["hog"]["sha256"] != train.digest(run / "best.pt")
            or match["players"]["general"]["sha256"] != checkpoint["general_sha256"]):
        raise ValueError("验收环境或参赛者与训练记录不同")
    verdict = test["verdict"]
    return dict(scope="fl16-offline", sha256=train.digest(run / "best.pt"),
                parent_sha256=checkpoint["parent_sha256"], general_sha256=checkpoint["general_sha256"],
                runtime=training["runtime"], ladder=test["matchup" if mirror else "ladder"],
                prior_start=checkpoint["hog26_tactics"]["start"], prior_end=meta["duels"]["prior_end"],
                offline=training["offline"], stages=stages, evaluation=test, success=verdict["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "general", "run", "evaluation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mirror", action="store_true", help="双方使用速猪，冻结旧版基准")
    result = verify(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if result["success"] else 2)
