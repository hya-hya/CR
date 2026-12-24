"""使用已提交的技能训练权重和同一排程，独立实测满并发采集、更新与归档。"""
import argparse
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch
import json
from pathlib import Path
import time

import numpy as np
import torch

from native_runner.training.replay252k.train import digest
from tools import train_fl_skills as train
from native_runner.training.replay252k.arena_runtime import state_digest


def load(source, step):
    path = source / f"stage-{step:03}.pt"
    report = json.loads(path.with_suffix(".json").read_bytes())
    if (digest(path) != report["sha256"] or report["parent"] != train.SHA
            or report["stages"] != step or report["completed"] != step * train.WIDTH):
        raise ValueError("基准权重或训练记录变化")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["skill_step"] != step or state["skill_parent"] != train.SHA:
        raise ValueError("基准权重身份错误")
    return state


def summary(game):
    # 历史训练和独立会话的代号与归档路径不同。比较落盘后的同类型 JSON 值。
    native = game["native"]
    return {**game, "native": {k: native[k] for k in ("seed", "match_sha256", "terminal_tick", "result_raw", "crowns")}}


def measure(source, out, step, env, arena):
    state = load(source, step - 1)
    model, heads = train.modules(state)
    opt = torch.optim.AdamW([
        dict(params=model.parameters()), dict(params=[*heads.gate.parameters(), *heads.value.parameters()]),
        dict(params=heads.tactics.parameters()), dict(params=heads.forms.parameters()),
    ])
    opt.load_state_dict(state["optimizer"])
    k = step - 1
    cross = bool(k % 2)
    torch.cuda.synchronize()
    start = time.perf_counter()
    matches = train.schedule(state["cards"], k)
    participants = [(model, heads)]
    if cross:
        frozen = train.modules(load(source, 2 * (k // 4)))
        for module in frozen:
            module.requires_grad_(False)
        participants.insert(0, frozen)
    rng = np.random.default_rng([train.SEED, k, 1])
    torch.manual_seed(train.SEED + step)
    actor = train.batch_games.BatchActor(train.WIDTH, participants)
    before = heads.forms.decision.weight.detach().clone()
    grid = heads.forms.place[-1].weight.detach().clone()
    ready = time.perf_counter()
    profile = Counter()
    request = env.native._native._request

    def timed(command):
        reply = request(command)
        if "batch_v" in reply and "bytes" in reply:
            for key, value in reply.items():
                if key.endswith("_ns") or key in ("active", "ticks"):
                    profile[key] += value
        return reply

    def update(arrays):
        return train.batch_games.ppo_update(model, heads, opt, rng, arrays, train.round_games.PARALLEL["lanes"])

    with patch.object(env.native._native, "_request", timed):
        games, fit, cost = arena.play(actor, matches, update, rows="ppo")
    del actor
    env.check_reference()
    casts, evolved = train.stats(matches, games, cross)
    if not casts or not evolved or len(games) != train.WIDTH or fit["steps"] < 1:
        raise ValueError("满批终局、技能或学习证据缺失")
    change = (heads.forms.decision.weight - before).detach().norm(dim=1)
    delta = dict(gate=change[0].item(), skill=change[1].item(),
                 place=(heads.forms.place[-1].weight - grid).detach().norm().item())
    if (not all(np.isfinite(x) and x > 0 for x in delta.values())
            or not all(torch.isfinite(v).all() for v in (*model.state_dict().values(), *heads.state_dict().values()))):
        raise ValueError("技能更新无效或模型含非有限权重")
    path = out / f"bench-{step:03}.pt"
    torch.save(dict(weights=model.state_dict(), rl_heads=heads.state_dict(), optimizer=opt.state_dict()), path)
    row = dict(scope="independent_benchmark", step=step, runtime=env.training_identity["sha256"],
               games=games, update=fit, delta=delta, timing=cost, profile=profile, setup_seconds=ready - start,
               sha256=digest(path))
    train.save(out, f"bench-{step:03}.json", row)
    elapsed = time.perf_counter() - start
    expected = json.loads((source / f"stage-{step:03}.json").read_bytes())
    actual = json.loads((out / f"bench-{step:03}.json").read_bytes())
    differences = sum(summary(a) != summary(b) for a, b in zip(expected["games"], actual["games"], strict=True))
    row.pop("games")
    row.update(stage_seconds=elapsed, worlds=len(games), ticks=sum(g["ticks"] for g in games),
               different_games=differences, state_sha256=state_digest(model, heads, opt))
    train.save(out, f"timing-{step:03}.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def benchmark(source, out, steps):
    torch.set_num_threads(4)
    torch.manual_seed(train.SEED)
    if not steps or min(steps) < 5 or len(set(steps)) != len(steps):
        raise ValueError("请指定第 5 阶段起的不同完整阶段")
    if digest(train.PARENT) != train.SHA:
        raise ValueError("父模型摘要变化")
    out.mkdir()
    with ExitStack() as stack:
        env, runtime = train.rl.environment(out / "arena", stack=stack)
        train.round_games.preflight(env)
        arena = train.round_games.parallel_arena(out, env, runtime, load(source, steps[0] - 1)["cards"])
        train.validate_geometry(env, arena)
        train.save(out, "runtime.json", env.training_identity)
        train.rl.ops()
        for step in steps:
            measure(source, out, step, env, arena)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stages", nargs="+", type=int, default=[13, 14])
    args = parser.parse_args()
    benchmark(args.source, args.out, args.stages)
