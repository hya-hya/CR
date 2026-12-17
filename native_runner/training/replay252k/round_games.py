"""按小批次更新策略，逐局核验整轮博弈。"""

from functools import partial
from itertools import islice
import math

from . import arena_runtime, duel, reinforcement as rl, tactics, volume


# 独立训练包使用整局双侧轨迹更新。旧报告仍按每批四局复核。
PARALLEL = dict(version=1, width=32, lanes=16, decision_ticks=5, windows=8, precision="fp32")


def preflight(env):
    from .batch_games import collector

    identity = env.native.confirm_identity()
    if identity.get("batch_v") != 1 or identity.get("wait_windows", 0) < PARALLEL["windows"]:
        raise ValueError("独立训练包缺少 32 局并行采集或等待合并能力")
    collector()


def parallel_arena(out, env, runtime, cards):
    from .batch_games import Arena

    return Arena(env, runtime, cards, out.with_name(out.name + ".arena") / "traces",
                 PARALLEL["width"], PARALLEL["decision_ticks"], PARALLEL["windows"])


def fixtures(decks, target, rng, epoch):
    """卡池无放回轮换，完整换边对共享种子。奇数尾局逐轮交替。"""
    if not decks or target < 1 or len({frozenset(deck) for deck in decks}) != len(decks):
        raise ValueError("卡组池为空、重复或对战数量无效")
    seeds = rng.choice(2**31 - 1, size=(target + 1) // 2, replace=False)
    for i, seed in enumerate(seeds):
        if i % len(decks) == 0:
            order = rng.permutation(len(decks))
        owners = (0, 1) if 2 * i + 1 < target else ((epoch - 1) % 2,)
        yield decks[order[i % len(decks)]], seed, owners


def ppo(out, epoch, target, env, runtime, model, heads, opt, cards, rng, stats, *, progress=None, parallel=None,
        config=None):
    if (config is not None) != hasattr(heads, "tactics") or (config and parallel is None):
        raise ValueError("局势策略与采集器不一致")
    seeds = rng.choice(2**31 - 1, size=target, replace=False)
    sums = dict(decisions=0, steps=0, updates=0, early_stops=0, loss=0., kl=0., batches=[])
    width = 4
    if parallel is None:
        sampler = rl.Actor.ppo(model, heads)
    else:
        from .batch_games import BatchActor, ppo_matches, ppo_update

        count, actor, critic = stats.tolist()
        if count <= 0 or not all(map(math.isfinite, (count, actor, critic))):
            raise ValueError("离线强化学习监督无效")
        width = parallel.width
        sampler = BatchActor(width, [(model, heads)])
        update = partial(ppo_update, model, heads, opt, rng, lanes=PARALLEL["lanes"])
    path = out / f"ppo-{epoch}.jsonl.gz"
    with (progress.journal(path, rng, sums) if progress else volume.Journal(path)) as log:
        if parallel and log.count != target and log.count % width:
            raise ValueError("并行自博弈断点未对齐批次")
        for start in range(log.count, target, width):
            group = seeds[start:start + width]
            if config:
                # 每批采样之前退火一次，采样和更新之间不改变初值。恢复沿用已提交场次。
                prior = tactics.remaining(config, epoch, (start + len(group)) / target)
                amount = tactics.remaining(config, epoch, start / target) - prior
                tactics.decay(model, heads, cards, config, amount)
                before = tactics.snapshot(heads)
            if parallel is None:
                part = rl.run(env, runtime, model, heads, opt, cards, len(group), rng, stats,
                              seeds=group, sampler=sampler)
            else:
                games, fit, _ = parallel.play(sampler, ppo_matches(group), update)
                part = dict(recipe=rl.RECIPE, runtime=runtime, games=games, matches=len(group),
                            offline_plays=int(count), awr=actor / count, value_mse=critic / count, **fit)
            rl.validate({"reinforcement": part})
            if config:
                delta = (tactics.snapshot(heads) - before).norm().item()
                if not math.isfinite(delta) or delta <= 0:
                    raise ValueError("局势策略未有效更新")
                part["quality"].update(prior=prior, tactics_delta=delta)
                sums["prior_end"] = prior
            sums["batches"].append(dict(matches=part["matches"], steps=part["steps"], decisions=part["decisions"],
                                        early_stop=part["early_stop"], kl=part["kl"], loss=part["loss"], **part["quality"]))
            for game in part["games"]:
                log.append(game)
            for key in ("decisions", "steps", "loss", "kl"):
                sums[key] += part[key]
            sums["updates"] += 1
            sums["early_stops"] += int(part["early_stop"])
            for key in ("offline_plays", "awr", "value_mse"):
                sums[key] = part[key]
            if progress:
                progress.commit(log, rng, sums, target)
            if log.count % 100 == 0 or log.count == target:
                print(f"PPO 已完成 {log.count}/{target} 局", flush=True)
    for key in ("loss", "kl"):
        sums[key] /= sums["updates"]
    return dict(recipe=rl.RECIPE, runtime=runtime, matches=log.count, journal=log.report(), **sums)


def cross(out, epoch, target, env, runtime, players, decks, rng, cards, model, optimizer, *, progress=None, parallel=None):
    # 排程与更新随机流分离，恢复时重建全部换边对，不重放已经完成的优化。
    planned = iter(list(fixtures(decks, target, rng, epoch)))
    sums = dict(steps=0, plays=0, loss=0., **duel.summary([]))
    pairs = 4
    if parallel is None:
        actors = {role: rl.Actor(p.model, p.heads) for role, p in players.items()}
    else:
        from .batch_games import BatchActor, cross_matches, cross_update

        pairs = parallel.width // 2
        actors = BatchActor(parallel.width, [(players[k].model, players[k].heads) for k in ("general", "hog")])
        update = None if optimizer is None else partial(
            cross_update, model, optimizer, rng, lanes=PARALLEL["lanes"])
    path = out / f"duel-{epoch}.jsonl.gz"
    with (progress.journal(path, rng, sums) if progress else volume.Journal(path)) as log:
        if parallel and log.count != target and log.count % parallel.width:
            raise ValueError("交叉博弈断点未对齐批次")
        planned = islice(planned, (log.count + 1) // 2, None)
        while group := list(islice(planned, pairs)):
            if parallel is None:
                part = duel.run(env, runtime, players, decks, len(group), rng, cards, model, optimizer,
                                fixtures=group, actors=actors)
            else:
                games, fit, _ = parallel.play(actors, cross_matches(group), update)
                part = dict(games=games, transfer=fit, **duel.summary(games))
            for game in part["games"]:
                log.append(game)
            for key in duel.summary([]):
                sums[key] += part[key]
            if optimizer is not None:
                fit = part["transfer"]
                sums["steps"] += fit["steps"]
                sums["plays"] += fit["plays"]
                sums["loss"] += fit["loss"] * len(part["games"])
            if progress:
                progress.commit(log, rng, sums, target)
            if log.count % 200 == 0 or log.count == target:
                print(f"交叉博弈已完成 {log.count}/{target} 局", flush=True)
    transfer = None if optimizer is None else dict(steps=sums["steps"], plays=sums["plays"],
                                                   loss=sums["loss"] / log.count)
    return dict(recipe=duel.RECIPE, runtime=runtime, matches=log.count, journal=log.report(),
                players={k: v.info for k, v in players.items()}, transfer=transfer,
                **{k:sums[k] for k in duel.summary([])})


def validate_batches(data, executed, width, *, offline):
    """按当轮配方复算各采集批次实际进入梯度的决策，早停触发批次不计步。"""
    batches = data.get("batches", [])
    if not batches or len(batches) != data["updates"]:
        raise ValueError("缺少 PPO 采集批次")
    # 采集器和断点按批次依次累加。Python 3.12 的内置 sum 对浮点数使用补偿求和，
    # 在相同原始记录上也可能相差一个末位。按写入顺序复算，仍要求完全相等。
    loss, kl = 0., 0.
    for i, item in enumerate(batches):
        size = min(width, data["matches"] - i * width)
        stopped = item["early_stop"]
        expected = item["decisions"] * rl.RECIPE["passes"]
        if (item["matches"] != size or item["steps"] < 1
                or not 2 * size <= item["plays"] <= item["decisions"]
                or (offline and item["plays"] != executed[i])
                or not 0 <= item["clipped"] <= item["scored"] <= expected
                or not 0 < item["scored"] or (item["scored"] < expected) != stopped
                or (max(item["kl"], item["max_play_drift"]) > rl.RECIPE["target_kl"]) != stopped
                or min(item["kl"], item["max_play_drift"], item["max_wait_drift"]) < 0
                or min(item["max_gradient_norm"], item["advantage_std"]) <= 0
                or not all(map(math.isfinite, item.values()))):
            raise ValueError("PPO 批次出牌、损失、梯度或早停证据不符")
        loss += item["loss"]
        kl += item["kl"]
    if (sum(b["early_stop"] for b in batches) != data["early_stops"]
            or any(sum(b[k] for b in batches) != data[k] for k in ("matches", "decisions", "steps"))
            or loss / len(batches) != data["loss"] or kl / len(batches) != data["kl"]):
        raise ValueError("PPO 批次与整轮统计不一致")


def validate(out, row, decks, target, *, cards=None):
    volume.verify_coverage(out, row, target, specialist=row["train_recipe"]["hog26_only"])
    target = volume.validate(row, target)
    epoch = row["epoch"]
    ppo_data, cross_data = row["reinforcement"], row["duels"]
    runtime = ppo_data["runtime"]
    offline = row["train_recipe"].get("arena") == "fl16-offline"
    config = row["train_recipe"].get("parallel_arena")
    if config is not None and (not offline or config != PARALLEL):
        raise ValueError("并行博弈配方不符")
    width = PARALLEL["width"] if config else 4
    if "ladder" in row["train_recipe"]:
        from . import ladder
        return ladder.validate(out, row, cards, width)
    if (ppo_data["updates"] != (target + width - 1) // width or ppo_data["steps"] < ppo_data["updates"]
            or ppo_data["decisions"] < 2 * target):
        raise ValueError("PPO 更新数量不足")
    seeds = set()
    executed = []
    for i, game in enumerate(volume.read(out, ppo_data["journal"], f"ppo-{epoch}.jsonl.gz")):
        if offline:
            if config and game.get("decision_ticks") != config["decision_ticks"]:
                raise ValueError("并行决策间隔不符")
            arena_runtime.verify_trace(out, game)
        rl.validate({"reinforcement": dict(ppo_data, matches=1, games=[game])})
        if i % width == 0:
            executed.append(0)
        executed[-1] += game["executed"]
        seeds.add(game["seed"])
    if len(seeds) != target:
        raise ValueError("PPO 缺局或重复种子")
    if ppo_data["recipe"] == rl.RECIPE:
        validate_batches(ppo_data, executed, width, offline=offline)
    seeds.clear()
    pool = set(decks)
    seen = set()
    plays = count = 0
    totals = duel.summary([])
    players = cross_data["players"]
    expected_recipe = duel.RECIPE if ppo_data["recipe"] == rl.RECIPE else duel.LEGACY_RECIPE
    if (cross_data["recipe"] != expected_recipe or cross_data["runtime"] != runtime
            or set(players) != {"general", "hog"} or players["general"]["sha256"] == players["hog"]["sha256"]
            or any(k != p["role"] or len(p["sha256"]) != 64 or not 0 <= p["joint"] <= 1
                   or not math.isfinite(p["loss"]) for k, p in players.items())):
        raise ValueError("双模型参赛者或环境不符")
    for i, game in enumerate(volume.read(out, cross_data["journal"], f"duel-{epoch}.jsonl.gz")):
        if offline:
            if config and game.get("decision_ticks") != config["decision_ticks"]:
                raise ValueError("并行决策间隔不符")
            arena_runtime.verify_trace(out, game)
        deck = tuple(game["deck"])
        if i % 2 == 0:
            if len(seen) == len(pool):
                seen.clear()
            if deck not in pool or deck in seen or game["seed"] in seeds:
                raise ValueError("换边组种子或卡组轮换错误")
            seen.add(deck)
            seeds.add(game["seed"])
            pair = deck, game["seed"]
        owner = (epoch - 1) % 2 if i == target - 1 and target % 2 else i % 2
        if ((deck, game["seed"]) != pair or game["hog_owner"] != owner or not game["reason"]
                or game["reason"] == "draw_or_unexposed_tiebreak" or game["ticks"] <= 0
                or game["result"] not in ([-1, 1], [1, -1], [0, 0]) or len(game["plays"]) != 2
                or min(game["plays"]) < 1 or sum(game["plays"]) != game["executed"]):
            raise ValueError("换边、终局或执行证据错误")
        for key, value in duel.summary([game]).items():
            totals[key] += value
        plays += game["executed"]
        count += 1
    if count != target or any(cross_data[k] != v for k, v in totals.items()):
        raise ValueError("交叉博弈场数或结果不符")
    fit = cross_data["transfer"]
    if row["train_recipe"]["fresh_holdout"] is None:
        if not fit or fit["plays"] != plays or fit["steps"] < (target + 7) // 8 or not math.isfinite(fit["loss"]):
            raise ValueError("交叉博弈监督不足")
    elif fit is not None:
        raise ValueError("独立留出实验不能接收历史模型监督")
