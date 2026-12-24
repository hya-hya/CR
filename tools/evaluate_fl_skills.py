"""复核技能训练、独立换边对战、导出安卓对手，评估数据不回流训练。"""
import argparse
from collections import Counter
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from fl_royale.on_device.python.replay_policy import Hog26Policy
from fl_royale.models import DEFAULT_CATALOG, read_catalog
from native_runner.training.replay252k import arena_runtime, batch_games, reinforcement, round_games, train, volume
from tools import fl_skill_evidence
from tools import train_fl_skills as run
from tools.fl_skills_report import report as progress_report


def read(path):
    return json.loads(path.read_bytes())


def check_training(root, rounds):
    info = read(root/"progress.json")
    if (info["parent"] != run.SHA or run.SHA != train.digest(run.PARENT) or
            info["rounds"] != rounds or info["stages"] != rounds*2 or
            info["target"] != info["completed"] or info["completed"] != rounds*2*run.WIDTH):
        raise ValueError("训练未完成或起点、配额不符")
    run.runtime_record(root, info["runtime"])
    state = torch.load(root/info["checkpoint"], map_location="cpu", weights_only=True)
    if state["skill_step"] != rounds*2 or state["skill_parent"] != run.SHA:
        raise ValueError("模型与训练终点不符")
    audit(root, state, info)
    return state, info


def audit(root, state, info):
    history = {0: run.SHA}
    total, casts = Counter(), 0
    verify = partial(arena_runtime.verify_trace, root)
    verified_runtimes = set()
    for k in range(info["stages"]):
        path = root/f"stage-{k+1:03}.pt"
        row = read(path.with_suffix(".json"))
        games = row.pop("games")
        if row["runtime"] not in verified_runtimes:
            run.runtime_record(root, row["runtime"])
            verified_runtimes.add(row["runtime"])
        if (len(games) != run.WIDTH or row["stages"] != k+1
                or row["checkpoint"] != path.name or row["sha256"] != train.digest(path)
                or row["opponent"] != (history[2*(k//4)] if k%2 else None)
                or row["update"]["steps"] < 1 or any(not np.isfinite(v) or v <= 0 for v in row["delta"].values())):
            raise ValueError(f"阶段 {k+1} 缺少有效对局、冻结对手或更新")
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(verify, games))
        history[k+1] = row["sha256"]
        count, counts = run.stats(run.schedule(state["cards"], k), games, bool(k%2))
        total.update(counts)
        casts += count
        if (casts != row["casts"] or total != {int(key): v for key, v in row["evolved"].items()}
                or count != row["stage_casts"] or len(total) != row["coverage"]):
            raise ValueError("技能或觉醒次数不一致")
    if row != info or set(total) != set(run.EVO):
        raise ValueError("缺少觉醒覆盖或进度文件不一致")


def fixtures(cards, index):
    # 独立种子区间。两方同卡组，第一批速猪镜像，第二批轮换不同的觉醒卡组。
    base = run.schedule(cards, 10001 + index*2, evaluation=True)
    varied = [m for step in (10003, 10005) for m, o in run.schedule(cards, step, evaluation=True)
              if not o and m.deck0 != run.HOG[0]] if index else []
    matches = []
    for i in range(0, run.WIDTH, 2):
        m, _ = base[i]
        deck, forms = run.HOG
        if index:
            deck, forms = varied[i//2].deck0, varied[i//2].deck0_form_availability
        match = replace(m, deck0=deck, deck1=deck, deck0_form_availability=forms, deck1_form_availability=forms)
        matches.extend([(match, 0), (match, 1)])
    return matches


def summarize(matches, games):
    if len(games) != 1024 or len({m.seed for m, _ in matches}) != 512:
        raise ValueError("独立评估配额错误")
    casts, counts = run.stats(matches, games, True)
    outcomes = []
    for i, ((m, o), game) in enumerate(zip(matches, games, strict=True)):
        result = game["native"]["result_raw"]
        if (o != i%2 or m != matches[i-i%2][0] or m.deck0 != m.deck1
                or m.deck0_form_availability != m.deck1_form_availability
                or game["result"][o] != (0 if result == -1 else 1 if result == o else -1)):
            raise ValueError("缺少同种子换边或终局冲突")
        outcomes.append(game["result"][o])
    pairs = np.array(outcomes).reshape(-1, 2).mean(1)
    return dict(wins=outcomes.count(1), draws=outcomes.count(0), losses=outcomes.count(-1),
                win_rate=outcomes.count(1)/len(games), paired_net=float(pairs.mean()),
                paired_se=float(pairs.std(ddof=1)/np.sqrt(len(pairs))), casts=casts,
                opponent_casts=sum(g["skills"][1-g["hog_owner"]][0] for g in games), evolved=dict(counts))


def evaluate(root, state, info):
    if volume.EVAL_GAMES != 2*run.WIDTH:
        raise ValueError("独立评估配额变化")
    torch.set_num_threads(4)
    torch.manual_seed(run.SEED)
    baseline = torch.load(run.PARENT, map_location="cpu", weights_only=True)
    participants = [run.modules(baseline), run.modules(state)]
    for group in participants:
        for net in group:
            net.requires_grad_(False)
    results = {}
    with ExitStack() as stack:
        env, runtime = reinforcement.environment(root/"evaluation", stack=stack)
        if env.training_identity["live_reference"] != run.runtime_record(root, info["runtime"])["live_reference"]:
            raise ValueError("评估与训练参考引擎不同")
        run.save(root, "evaluation-runtime.json", env.training_identity)
        round_games.preflight(env)
        arena = round_games.parallel_arena(root/"evaluation", env, runtime, state["cards"])
        run.validate_geometry(env, arena)
        for index, key in enumerate(("hog", "evolution")):
            matches = fixtures(state["cards"], index)
            torch.manual_seed(run.SEED + 10001 + 2*index)
            actor = batch_games.BatchActor(run.WIDTH, participants)
            games, _, timing = arena.play(actor, matches)
            del actor
            env.check_reference()
            for game in games:
                arena_runtime.verify_trace(root/"evaluation", game)
            results[key] = summarize(matches, games)
            results[key]["actions"] = fl_skill_evidence.metrics(root/"evaluation", games)
            run.save(root, f"evaluation-{key}.json", dict(summary=results[key], games=games, timing=timing,
                     runtime=runtime, sha256=info["sha256"], parent=run.SHA))
            run.record(root, "独立评估", group=key, **results[key])
    report = dict(results=results, matches=volume.EVAL_GAMES, runtime=runtime, sha256=info["sha256"],
                  baseline=run.BASELINE.label, parent=run.SHA)
    run.save(root, "evaluation.json", report)
    return report


def catalog(root, info):
    spec = read(DEFAULT_CATALOG)
    row = next(m for m in spec["models"] if m["id"] == "hog26_tactics")
    row.update(replay_checkpoint=info["checkpoint"], replay_sha256=info["sha256"],
               label=f'速猪 2.6 · 技能自博弈 {info["completed"]:,} 场',
               description="英雄火枪手主动技能、觉醒加农炮和觉醒骷髅兵")
    spec.update(models=[row], default=row["id"])
    run.save(root, "ai_catalog.json", spec)
    path = root/"ai_catalog.json"
    read_catalog(path).models[0].verify()
    return path


def package(root, info, state):
    apk = root/"fl-royale.apk"
    spec = catalog(root, info)
    if not apk.exists():
        subprocess.run(["./run_fl_royale.sh", "build", "--offline", "--catalog", str(spec),
                        "--output", str(apk)], check=True)
    receipt = read(apk.with_suffix(".build.json"))
    digest = train.digest(apk)
    if receipt["apk_sha256"] != digest:
        raise ValueError("安卓包摘要与构建回执不符")
    policy = Hog26Policy.load(apk)
    expected = {**state["weights"], **state["rl_heads"]}
    if not policy.skills or set(expected) != set(policy.w) or any(
            not np.array_equal(v.numpy(), policy.w[k]) for k, v in expected.items()):
        raise ValueError("安装包内的策略与评估权重不一致")
    run.record(root, "技能版已打包", apk=str(apk), apk_sha256=digest, checkpoint=info["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    with (root/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, info = check_training(root, args.rounds)
        evaluate(root, state, info)
        progress_report(root)
        if args.build:
            package(root, info, state)
