"""独立测量 FL16 原生 PPO 与换边对战的首批开销。只在内存中更新，不能计入训练配额。"""

import argparse
import hashlib
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from native_runner.training.replay252k import arena_runtime, duel, reinforcement as rl, round_games, train, volume
from tools.verify_ppo_fl16 import require
from tools.verify_replay252k_progress import audit, audit_game


def measure(env, run):
    step = env.native.step
    windows = 0
    elapsed = 0.

    def timed_step(ticks):
        nonlocal windows, elapsed
        start = perf_counter()
        result = step(ticks)
        elapsed += perf_counter() - start
        windows += 1
        return result

    with patch.object(env.native, "step", timed_step):
        torch.cuda.synchronize()
        start = perf_counter()
        result = run()
        torch.cuda.synchronize()
        duration = perf_counter() - start
    return dict(seconds=duration, step_seconds=elapsed, windows=windows, result=result)


def verify(out, report, backend):
    checks = []
    for game in report["result"]["games"]:
        a = b = duel.HOG
        if "hog_owner" in game:
            deck = tuple(game["deck"])
            a, b = (deck, duel.HOG) if game["hog_owner"] else (duel.HOG, deck)
        match = rl.MatchConfig(deck0=a, deck1=b, seed=game["seed"], location=15000000)
        checks.append(audit_game(out, game, backend, match))
    report["checks"] = checks


def state_digest(*modules):
    """按名称、形状、类型和原始字节核对权重与优化器，排除序列化文件元数据。"""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            value = item.detach().cpu().contiguous()
            visit((str(value.dtype), tuple(value.shape)))
            digest.update(value.numpy().tobytes())
        elif isinstance(item, dict):
            visit(list(item.items()))
        elif isinstance(item, (list, tuple)):
            visit(len(item))
            for part in item:
                visit(part)
        else:
            digest.update(json.dumps(item, allow_nan=False).encode() + b"\0")

    for module in modules:
        visit(module.state_dict())
    return digest.hexdigest()


def parallel_sample(out, env, runtime, state, model, heads, opt, other, players, decks, cards, seed):
    """各测一个满批和一个尾批，独立回读所有原生轨迹。"""
    width = round_games.PARALLEL["width"]
    full, tail = divmod(volume.ARENA_GAMES, width)
    sample = width + tail
    start = perf_counter()
    arena = round_games.parallel_arena(out, env, runtime, cards)
    ppo = round_games.ppo(out, 1, sample, env, runtime, model, heads, opt, cards,
                          np.random.default_rng(seed + 2**33), state["stats"]["rl"], parallel=arena)
    split_time = perf_counter()
    ppo_hash = state_digest(model, heads, opt)
    start += perf_counter() - split_time
    env.check_reference()
    paired = round_games.cross(out, 1, sample, env, runtime, players, decks,
                               np.random.default_rng(seed + 2**34), cards, model, other, parallel=arena)
    env.check_reference()
    elapsed = perf_counter() - start
    final_hash = state_digest(model, heads, opt, other)
    total = elapsed
    for stage, result in (("ppo", ppo), ("duel", paired)):
        games = list(volume.read(out, result["journal"], f"{stage}-1.jsonl.gz"))
        require(len(games) == sample, "短测局数不足")
        report = dict(result=dict(games=games, **result))
        verify(out, report, env.training_identity["backend"])
        (out / f"{stage}.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    require([item["games"] for item in arena.timings] == [width, tail] * 2, "满批或尾批数量错误")
    total += (full - 1) * sum(item["seconds"] for item in arena.timings if item["games"] == width)
    return dict(scope="isolated_fl16_parallel", recipe=round_games.PARALLEL, games_per_stage=sample,
                ppo_state_sha256=ppo_hash, final_state_sha256=final_hash,
                sample_seconds=elapsed, batches=arena.timings, projected_seconds=total)


def benchmark(source, out, *, throughput=False, parallel=False):
    audit(source)
    state = torch.load(source / "pending-arena.pt", weights_only=True, map_location="cpu")
    identity = state["identity"]
    options = identity["options"]
    target = volume.ARENA_GAMES
    require(identity["arena_games"] == target and identity["rl_recipe"] == rl.RECIPE
            and identity["duel_recipe"] == duel.RECIPE and options["fresh_holdout"] == "None",
            "只支持当前配方的常规训练断点")
    cards = identity["cards"]
    data = Path(options["data"])
    require(train.digest(data) == train.DATA_SHA == identity["data_sha256"], "回放缓存摘要不符")
    ranking = data.with_name("duel-ranking.json") if options["duel_ranking"] == "None" else Path(options["duel_ranking"])
    with np.load(data) as z:
        require(cards == z["cards"].tolist(), "卡牌词表不同")
        players = duel.load_players(ranking, data.parent, cards, z["tags"], train.split(z["n"]), "cuda")
    require(identity["players"] == {k: v.info["sha256"] for k, v in players.items()}, "对战权重不符")
    decks = duel.pool(cards)
    model = train.Policy.from_weights(state["policy"]).cuda().eval()
    heads = rl.Heads().cuda()
    heads.load_state_dict(state["heads"])
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": rl.RECIPE["actor_lr"]},
                             {"params": heads.parameters(), "lr": rl.RECIPE["critic_lr"]}], weight_decay=0.)
    other = torch.optim.AdamW(model.parameters(), lr=duel.RECIPE["lr"], weight_decay=0.)
    seed = int(options["seed"])
    rng = np.random.default_rng(seed + 2**33)
    seeds = rng.choice(2**31 - 1, size=target, replace=False)
    cross = np.random.default_rng(seed + 2**34)
    fixtures = list(round_games.fixtures(decks, target, cross, 1))
    rl.ops()
    work = out.with_name(out.name + ".arena")
    out.mkdir()
    work.mkdir()
    arena_runtime.space_check(work, 104 if parallel else 12)
    with ExitStack() as stack:
        if throughput:
            # 临时配方仅影响本次计时，替换整个字典以免退出上下文后报告中的配方被还原。
            stack.enter_context(patch.object(rl, "RECIPE", dict(rl.RECIPE, batch=4096, shared_fp32=True)))
            stack.enter_context(patch.object(duel, "RECIPE", dict(duel.RECIPE, batch=4096, share_prefix=True)))
        env, runtime = rl.environment(work, stack=stack, offline=True)
        (out / "runtime.json").write_text(json.dumps(env.training_identity, indent=2))
        torch.cuda.set_rng_state(state["cuda_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if parallel:
            summary = parallel_sample(out, env, runtime, state, model, heads, opt, other, players, decks, cards, seed)
            (out / "timing.json").write_text(json.dumps(summary, indent=2))
            return summary
        sampler = rl.Actor.ppo(model, heads)
        ppo = measure(env, lambda: rl.run(env, runtime, model, heads, opt, cards, 4, rng,
                                          state["stats"]["rl"], seeds=seeds[:4], sampler=sampler))
        rl.validate({"reinforcement": ppo["result"]})
        verify(out, ppo, env.training_identity["backend"])
        del sampler
        actors = {k: rl.Actor(v.model, v.heads) for k, v in players.items()}
        paired = measure(env, lambda: duel.run(env, runtime, players, decks, 4, cross, cards, model,
                                               other, fixtures=fixtures[:4], actors=actors))
        duel.validate(paired["result"], runtime, 4, decks)
        verify(out, paired, env.training_identity["backend"])
        env.check_reference()

    for name, report in (("ppo", ppo), ("duel", paired)):
        (out / (name + ".json")).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return dict(scope="isolated_fl16_sample", throughput=throughput, ppo_games=4, duel_games=8,
                ppo_seconds=ppo["seconds"], duel_seconds=paired["seconds"],
                step_seconds=ppo["step_seconds"] + paired["step_seconds"],
                projected_seconds=target * (ppo["seconds"] / 4 + paired["seconds"] / 8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--parallel", action="store_true", help="32 并发，各测一个满批和一个尾批")
    mode.add_argument("--throughput", action="store_true", help="实验性大批次更新，仅测吞吐，不选轮")
    args = parser.parse_args()
    if args.parallel:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    print(json.dumps(benchmark(args.source, args.out, throughput=args.throughput, parallel=args.parallel), indent=2))
