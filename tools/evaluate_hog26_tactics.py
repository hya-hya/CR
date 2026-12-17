"""在同一份换边排程上独立评估冻结的速猪权重。只用 FL16 原生内存轨迹。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch

from native_runner.training.replay252k import arena_runtime, duel, ladder, reinforcement as rl, round_games, train, volume
from tools.benchmark_replay252k_arena import state_digest
from tools.verify_replay252k_progress import audit_game


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def entrant(run, role, cards, tags, partitions, reset):
    train.verify_selection(run)
    train.verify_partitions(run, tags, partitions)
    state, sha = train.load_checkpoint(run, cards)
    row = state["metrics"]
    if bool(row["train_recipe"]["hog26_only"]) != (role == "hog") or row["train_recipe"].get("fresh_holdout"):
        raise ValueError("参赛角色或训练分区不符")
    model = train.Policy.from_weights(state["weights"]).cuda().eval().requires_grad_(False)
    heads = rl.restore(state).cuda().eval().requires_grad_(False)
    dev = (row["hog26"] if role == "hog" else row)["dev"]
    info = dict(path=str(run.resolve()), role=role, sha256=sha, joint=train.mobile_joint(dev),
                loss=dev["mobile"]["card_nll"] + dev["mobile"]["cell_nll"])
    if reset:
        from native_runner.training.replay252k import tactics

        # 只回退局势网络，保留相同的主模型、门、探索概率初值、合法性和人工初值剩余量。
        if not hasattr(heads, "tactics"):
            raise ValueError("消融需要局势权重")
        heads.tactics = tactics.Tactics().cuda().eval().requires_grad_(False)
        info["ablation"] = "initial_tactics_outputs"
    return duel.Entrant(model, heads, info)


class RecordedArena:
    """仅在冻结验收时保留两侧原始输入，不改变采样器或返回训练更新。"""
    def __init__(self, arena, out):
        self.arena = arena
        self.width = arena.width
        self.start = 0
        self.directory = out / "observations"
        self.directory.mkdir()

    def play(self, actors, matches, update):
        if update is not None:
            raise ValueError("冻结评估不允许更新参数")

        def record(arrays):
            hist, info, _, _, _ = arrays
            np.savez_compressed(self.directory / f"{self.start:03}.npz", hist=hist, info=info)

        result = self.arena.play(actors, matches, record, full_rows=True)
        self.start += len(matches)
        return result


def evaluate(data, general, hog, out, seed, *, reset=False, verify=False, top=False, mirror=False):
    if mirror and (top or reset):
        raise ValueError("同卡组验收必须使用双方完整速猪模型")
    if top and (seed != ladder.RECIPE["evaluation_seed"] or reset):
        raise ValueError("天梯验收使用固定种子和完整候选模型")
    if train.digest(data) != train.DATA_SHA:
        raise ValueError("回放数据不匹配")
    with np.load(data) as z:
        cards, tags, partitions = z["cards"].tolist(), z["tags"], train.split(z["n"])
    players = {"hog": entrant(hog, "hog", cards, tags, partitions, reset)}
    if mirror:
        from native_runner.training.replay252k import neural

        players["general"] = neural.frozen(general, cards, tags, partitions, "cuda")
        candidate = torch.load(hog / "best.pt", map_location="cpu", weights_only=True)
        if candidate.get("hog26_tactics", {}).get("recipe") != neural.RECIPE:
            raise ValueError("挑战者必须为纯神经速猪")
        decks = [duel.HOG]
    else:
        players["general"] = entrant(general, "general", cards, tags, partitions, False)
        decks = ladder.pool(cards, "test") if top else duel.pool(cards)
    target = volume.ARENA_GAMES

    def rng():
        return np.random.default_rng(seed + 2**34)

    def fingerprints():
        return {k: state_digest(p.model, p.heads) for k, p in players.items()}

    torch.manual_seed(seed)
    if not verify:
        work = out.with_name(out.name + ".arena")
        out.mkdir()
        work.mkdir()
        arena_runtime.space_check(work, target)
        rl.ops()
        with ExitStack() as stack:
            env, runtime = rl.environment(work, stack=stack, offline=True)
            round_games.preflight(env)
            save(out / "arena-runtime.json", env.training_identity)
            arena = round_games.parallel_arena(out, env, runtime, cards)
            if mirror:
                arena = RecordedArena(arena, out)
            before = fingerprints()
            report = round_games.cross(out, 1, target, env, runtime, players, decks, rng(), cards, None, None,
                                       parallel=arena)
            env.check_reference()
            if fingerprints() != before:
                raise ValueError("评估期间参赛权重发生变化")
            save(out / "result.json", dict(report, seed=seed, frozen=before))
    report = json.loads((out / "result.json").read_text())
    identity = json.loads((out / "arena-runtime.json").read_text())
    arena_runtime.verify_record(identity, "fl16-offline", report["runtime"])
    games = list(volume.read(out, report["journal"], "duel-1.jsonl.gz"))
    stats = duel.summary(games)
    if (report["seed"] != seed or report["frozen"] != fingerprints() or report["transfer"] is not None
            or report["players"] != {k: p.info for k, p in players.items()}
            or report["matches"] != target or len(games) != target
            or len({g["native"]["trace"] for g in games}) != target or any(report[k] != v for k, v in stats.items())):
        raise ValueError("独立评估记录不符")
    planned = ((deck, int(s) + 1, o) for deck, s, owners in round_games.fixtures(decks, target, rng(), 1)
               for o in owners)
    counts = np.zeros(3, dtype=np.int64)
    for game, (deck, number, owner) in zip(games, planned, strict=True):
        if (tuple(game["deck"]), game["seed"], game["hog_owner"]) != (deck, number, owner):
            raise ValueError("换边或卡组不符")
        a, b = (deck, duel.HOG) if owner else (duel.HOG, deck)
        match = rl.MatchConfig(deck0=a, deck1=b, seed=number, location=15000000)
        counts += audit_game(out, game, identity["backend"], match)
    audit = dict(matches=target, seed_pairs=target // 2, executed=int(counts[0]), rejected=int(counts[1]),
                 drops=int(counts[2]), **stats, frozen=report["frozen"])
    if mirror:
        audit["observations"] = {
            path.name: train.digest(path) for path in sorted((out / "observations").glob("*.npz"))
        }
        if len(audit["observations"]) != len(range(0, target, round_games.PARALLEL["width"])):
            raise ValueError("验收缺少原生决策输入")
        sampled = {game["seed"] for game in games}
        for record in (hog / "metrics.jsonl").read_text().splitlines():
            row = json.loads(record)
            for stage, key in (("ppo", "reinforcement"), ("duel", "duels")):
                journal = row[key]["journal"]
                used = {g["seed"] for g in volume.read(hog, journal, f"{stage}-{row['epoch']}.jsonl.gz")}
                if sampled & used:
                    raise ValueError("验收与训练的原生种子交叠")
        if len(sampled) != target // 2 or players["general"].info["sha256"] == players["hog"].info["sha256"]:
            raise ValueError("冻结对手、换边或种子不符")
        sides = [sum(g["result"][o] == 1 for g in games if g["hog_owner"] == o) for o in (0, 1)]
        audit.update(matchup=ladder.MIRROR, opponent_sha256=neural.BASELINE, wins_by_owner=sides,
                     verdict=dict(wins=stats["hog_wins"], matches=target, win_rate=stats["hog_wins"] / target,
                                  passed=stats["hog_wins"] >= ladder.MIRROR["min_wins"]))
    if top:
        audit.update(ladder=ladder.RECIPE, verdict=ladder.verdict(stats), unique_decks=len(decks))
    if verify:
        if audit != json.loads((out / "audit.json").read_text()):
            raise ValueError("复核结果与原记录不同")
    else:
        save(out / "audit.json", audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "general", "hog", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--reset-tactics", dest="reset", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--mirror", action="store_true", help="首个模型目录为冻结的旧最强速猪，双方固定同卡组")
    parser.add_argument("--top", action="store_true", help="独立终极冠军卡组换边验收")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
