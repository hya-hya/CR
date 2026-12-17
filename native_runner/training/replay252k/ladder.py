"""终极冠军卡组的固定分区、随机换边排程和独立验收。"""

from collections import Counter, defaultdict
import csv
import hashlib
import io

import numpy as np

from . import duel, volume

SOURCE = duel.ROOT / "artifacts/ladder16/il1115/candidate-100/decks.csv"
RECIPE = dict(version=1, source="IL_Replay_1115/Ultimate Champion",
              sha256="2d2f09c19ec1c8f21f32966029a9c270910554e9b99f6251100067ee3ed663f1",
              minimum=100, split_seed=1766351, evaluation_seed=9173361,
              forms="base", tower=159000000, min_wins=401)


def pool(cards, split):
    """按基础八卡合并形态。固定划出四分之一卡组，仅用于评估。"""
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECIPE["sha256"]:
        raise ValueError("天梯卡组来源摘要不符")
    allowed = set(cards[1:]) - duel.EXCLUDED
    counts = defaultdict(Counter)
    for row in csv.DictReader(io.StringIO(raw.decode())):
        if row["tower"] != "tower-princess":
            continue
        deck = tuple(sorted(row[f"card_{i}"].removesuffix("-hero").removesuffix("-ev1") for i in range(8)))
        if len(set(deck)) != 8 or set(deck) == set(duel.DECK) or not set(deck) <= allowed:
            continue
        counts[deck].update({key: int(row[key]) for key in ("wins", "games")})
    ranked = sorted(k for k, v in counts.items() if v["games"] >= RECIPE["minimum"] and 2 * v["wins"] >= v["games"])
    decks = [tuple(duel.resolve_native_card(k).card_id for k in deck) for deck in ranked]
    if len(decks) != 127 or len(set(map(frozenset, decks))) != len(decks):
        raise ValueError("天梯卡组与词表不符")
    order = np.random.default_rng(RECIPE["split_seed"]).permutation(len(decks))
    return [decks[i] for i in {"train": order[32:], "test": order[:32]}[split]]


def verdict(stats):
    wins, draws, losses = (stats[k] for k in ("hog_wins", "draws", "general_wins"))
    if any(type(n) is not int or n < 0 for n in (wins, draws, losses)) or wins + draws + losses != volume.ARENA_GAMES:
        raise ValueError("缺少完整换边评估")
    return dict(wins=wins, matches=volume.ARENA_GAMES, win_rate=wins / volume.ARENA_GAMES,
                passed=wins >= RECIPE["min_wins"])


MIRROR = dict(version=1, matchup="hog26_vs_hog26", tower=159000000, forms="base", min_wins=400)


def schedule(cards, seed, cross, epoch, *, mirror=False):
    from .round_games import fixtures

    rng = np.random.default_rng(seed + (2**34 if cross else 2**33) + (epoch - 1) * 2**36)
    return [(d, int(s) + 1, o) for d, s, owners in fixtures([duel.HOG] if mirror else pool(cards, "train"), volume.ARENA_GAMES, rng, epoch)
            for o in owners]


def hog_rows(arrays):
    """原生数组以对局和阵营排序。每组四条轨迹只取首局 0 方与次局 1 方。"""
    histories, info, memory, stats, legal = arrays
    if len(histories) % 4:
        raise ValueError("速猪轨迹缺少换边")
    selected = np.arange(len(histories)).reshape(-1, 4)[:, [0, 3]].ravel()
    keep = np.isin(info[:, 0], selected)
    rows = info[keep]
    rows[:, 0] = np.searchsorted(selected, rows[:, 0])
    if not np.array_equal(np.unique(rows[:, 0]), np.arange(len(selected))):
        raise ValueError("速猪决策不完整")
    return histories[selected], rows, memory[keep], stats[keep], legal[keep]


def perturbations(recipe, count, seed, epoch, cross, start):
    """同种子换边两局使用相反方向，哪一侧先尝试更早出牌由独立随机流决定。"""
    if count % 2 or start % 2:
        raise ValueError("时机探索要求完整换边组")
    rng = np.random.default_rng([seed, epoch, int(cross), start, 6251])
    signs = rng.choice([-1., 1.], (2, count // 2, 1))
    hog, other = (signs * [1., -1.] * recipe["sigma"]).reshape(2, count)
    if cross:
        other.fill(0)
    # 采样器按角色排列，学习端按实际阵营排列，冻结对手的行不进入更新。
    ordered = np.stack((hog, other), 1)
    ordered[1::2] = ordered[1::2, ::-1].copy()
    return hog, other, hog if cross else ordered.ravel()


def pace_step(games, hog, recipe):
    """两点随机搜索，全局门只沿速猪实际收益差更新。两局同胜负时贡献为零。"""
    if len(games) != len(hog) or not len(games) or len(games) % 2:
        raise ValueError("时机探索与终局不符")
    rewards = np.asarray([g["result"][g["hog_owner"]] for g in games])
    return float(recipe["gain"] * (rewards * hog / recipe["sigma"]).mean())


def play(out, epoch, model, heads, optimizer, cards, rng, stats, progress, arena, runtime, config,
         seed, *, opponent=None):
    """同策略阶段双向 PPO。交叉阶段仅训练当前速猪侧，冻结选手的概率不进 PPO。"""
    import math
    from . import batch_games, reinforcement as rl, round_games, tactics

    cross = opponent is not None
    from . import neural
    mirror = config["recipe"] == neural.RECIPE
    plan = schedule(cards, seed, cross, epoch, mirror=mirror)
    target = len(plan)
    stage = "duel" if cross else "ppo"
    participants = [(model, heads)]
    if cross:
        participants.insert(0, (opponent.model, opponent.heads))
    actor = batch_games.BatchActor(arena.width, participants)
    count, awr, value = stats.tolist()
    if count <= 0 or not all(map(math.isfinite, (count, awr, value))):
        raise ValueError("缺少有效回放监督")
    sums = dict(decisions=0, steps=0, updates=0, early_stops=0, loss=0., kl=0., batches=[],
                **duel.summary([]))

    search = config["recipe"] == tactics.PACE_RECIPE
    shifts = None

    def update(arrays):
        return batch_games.ppo_update(model, heads, optimizer, rng, hog_rows(arrays) if cross else arrays,
                                      round_games.PARALLEL["lanes"], shifts=shifts)

    path = out / f"{stage}-{epoch}.jsonl.gz"
    with (progress.journal(path, rng, sums) if progress else volume.Journal(path)) as log:
        if log.count > target or (log.count != target and log.count % arena.width):
            raise ValueError("天梯博弈断点未对齐")
        for start in range(log.count, target, arena.width):
            block = plan[start:start + arena.width]
            matches = batch_games.cross_matches([(deck, number - 1, (owner,)) for deck, number, owner in block])
            prior = tactics.remaining(config, epoch, 1 if cross else (start + len(block)) / target)
            if not cross and not mirror:
                tactics.decay(model, heads, cards, config, tactics.remaining(config, epoch, start / target) - prior)
            if search:
                import torch
                hog, other, shifts = perturbations(config["recipe"], len(block), seed, epoch, cross, start)
                buf = actor.policies[-1].gate_shift
                buf.zero_()
                buf[-arena.width:][:len(block)].copy_(torch.from_numpy(hog))
                if not cross:
                    buf[:len(block)].copy_(torch.from_numpy(other))
            before = tactics.snapshot(heads)
            games, fit, _ = arena.play(actor, matches, update, full_rows=True)
            delta = (tactics.snapshot(heads) - before).norm().item()
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("天梯 PPO 局势网络没有有效更新")
            if search:
                # 必须先按采样时的扰动复核并完成 PPO，再调整下一批的参数中心。
                step = pace_step(games, hog, config["recipe"])
                with torch.no_grad():
                    heads.tactics.action.bias[0].add_(step)
                fit["quality"]["pace_step"] = step
                for game, h, o in zip(games, hog, other, strict=True):
                    game["gate_shifts"] = [float(h), float(o)]
            sums["batches"].append(dict(matches=len(games), steps=fit["steps"], decisions=fit["decisions"],
                                        early_stop=fit["early_stop"], kl=fit["kl"], loss=fit["loss"],
                                        prior=prior, tactics_delta=delta, **fit["quality"]))
            for game in games:
                log.append(game)
            for key, n in duel.summary(games).items():
                sums[key] += n
            for key in ("decisions", "steps", "loss", "kl"):
                sums[key] += fit[key]
            sums["updates"] += 1
            sums["early_stops"] += int(fit["early_stop"])
            sums["prior_end"] = prior
            if progress:
                progress.commit(log, rng, sums, target)
    for key in ("loss", "kl"):
        sums[key] /= sums["updates"]
    print(f"天梯 {stage} 完成 {log.count} 局，速猪胜 {sums['hog_wins']} 局", flush=True)
    return dict(recipe=rl.RECIPE, runtime=runtime, matches=log.count, journal=log.report(),
                offline_plays=int(count), awr=awr / count, value_mse=value / count,
                frozen_general=opponent.info if cross else None, **sums)


def validate(out, row, cards, width):
    import math
    from . import arena_runtime, reinforcement as rl, round_games, tactics

    cfg = row["train_recipe"]
    epoch = row["epoch"]
    target = volume.ARENA_GAMES
    from . import neural
    mirror = cfg["hog26_tactics"]["recipe"] == neural.RECIPE
    if (cfg["ladder"] != (MIRROR if mirror else RECIPE) or not cfg["hog26_only"] or cfg["arena"] != "fl16-offline"
            or cfg.get("parallel_arena") != round_games.PARALLEL
            or row["reinforcement"]["runtime"] != row["duels"]["runtime"]):
        raise ValueError("天梯训练环境或配方不符")
    for cross, stage in enumerate(("ppo", "duel")):
        data = row["duels" if cross else "reinforcement"]
        frozen = data["frozen_general"]
        if (data["matches"] != target or data["recipe"] != rl.RECIPE
                or data["updates"] != (target + width - 1) // width
                or (cross and (frozen["role"] != ("baseline" if mirror else "general") or frozen["sha256"] != cfg["general_sha256"]))
                or (not cross and frozen is not None)):
            raise ValueError("天梯训练批次或对手不符")
        games = list(volume.read(out, data["journal"], f"{stage}-{epoch}.jsonl.gz"))
        if len(games) != target or any(data[k] != n for k, n in duel.summary(games).items()):
            raise ValueError("天梯胜负统计不符")
        executed = []
        for i, (g, expected) in enumerate(zip(games, schedule(cards, cfg["seed"], cross, epoch, mirror=mirror), strict=True)):
            if ((tuple(g["deck"]), g["seed"], g["hog_owner"]) != expected or len(g["plays"]) != 2
                    or min(g["plays"]) < 1 or sum(g["plays"]) != g["executed"]
                    or g["decision_ticks"] != round_games.PARALLEL["decision_ticks"]):
                raise ValueError("天梯牌组、换边或原生执行数量不符")
            arena_runtime.verify_trace(out, g)
            rl.validate({"reinforcement": dict(data, games=[g], matches=1)})
            if i % width == 0:
                executed.append(0)
            executed[-1] += g["plays"][g["hog_owner"]] if cross else g["executed"]
        round_games.validate_batches(data, executed, width, offline=True)
        recipe = cfg["hog26_tactics"]["recipe"]
        if recipe == tactics.PACE_RECIPE:
            for index, batch in enumerate(data["batches"]):
                start = index * width
                block = games[start:start + width]
                hog, other, _ = perturbations(recipe, len(block), cfg["seed"], epoch, cross, start)
                if ([g["gate_shifts"] for g in block] != np.stack((hog, other), 1).tolist()
                        or batch["pace_step"] != pace_step(block, hog, recipe)):
                    raise ValueError("时机扰动与换边收益不符")
        if cross and (data["prior_end"] != row["reinforcement"]["prior_end"]
                      or any(b["prior"] != data["prior_end"] or not math.isfinite(b["tactics_delta"])
                             or b["tactics_delta"] <= 0 for b in data["batches"])):
            raise ValueError("交叉博弈局势更新或衰减记录不符")
