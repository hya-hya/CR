"""冻结策略换边评估与历史博弈复核。"""

from itertools import islice
import math

from . import arena_runtime, duel, reinforcement as rl, volume


# 独立训练包使用整局双侧轨迹更新。旧报告仍按每批四局复核。
LEGACY_PARALLEL = dict(version=1, width=32, lanes=16, decision_ticks=5, windows=8, precision="fp32")
FIVE_TICK_PARALLEL = dict(LEGACY_PARALLEL, version=2, width=volume.ARENA_GAMES, gradient_scope="full_batch")
# 每个合法原生拍由策略选择等待或行动，等待长度由连续的等待动作决定。
PARALLEL = dict(FIVE_TICK_PARALLEL, version=3, decision_ticks=1, windows=1, timing="policy_gate")
PARALLEL_RECIPES = (LEGACY_PARALLEL, FIVE_TICK_PARALLEL, PARALLEL)


def preflight(env):
    from .batch_games import collector

    identity = env.native.confirm_identity()
    if (identity.get("batch_v") != 1 or identity.get("wait_windows") != PARALLEL["windows"]
            or identity.get("batch_capacity") != PARALLEL["width"]):
        raise ValueError("独立训练包缺少 1024 局逐拍并行采集能力")
    collector()


def parallel_arena(out, env, runtime, cards):
    from .batch_games import Arena

    return Arena(env, runtime, cards, out.with_name(out.name + ".arena") / "traces")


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


def evaluate_cross(out, epoch, target, arena, runtime, players, decks, rng, *, visible_opponent_cells=False):
    """冻结双方权重，独立评估只生成逐局记录。"""
    from .batch_games import BatchActor, cross_matches

    if target != volume.EVAL_GAMES or arena.width != volume.ARENA_GAMES:
        raise ValueError("独立评估需要两批各 1024 局")
    planned = fixtures(decks, target, rng, epoch)
    actors = BatchActor(arena.width, [(players[k].model, players[k].heads) for k in ("general", "hog")])
    actors.visible_opponent_cells = visible_opponent_cells
    totals = duel.summary([])
    with volume.Journal(out / f"duel-{epoch}.jsonl.gz") as log:
        while group := list(islice(planned, arena.width // 2)):
            games, _, _ = arena.play(actors, cross_matches(group), None, rows=None)
            if len(games) != arena.width:
                raise ValueError("换边评估缺局")
            for game in games:
                log.append(game)
            for key, value in duel.summary(games).items():
                totals[key] += value
    return dict(recipe=duel.RECIPE, runtime=runtime, matches=log.count, journal=log.report(),
                players={k: v.info for k, v in players.items()}, transfer=None, **totals)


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
                or (width == PARALLEL["width"] and item["scored"] != item["steps"] * item["decisions"])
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


def verify_cadence(game, config):
    if config and game.get("decision_ticks") != config["decision_ticks"]:
        raise ValueError("并行决策间隔不符")
    if config == PARALLEL and (game["ticks"] <= 130 or game.get("frames") != game["ticks"] - 130 + 1):
        raise ValueError("逐拍博弈记录缺帧或帧数不符")


def validate(out, row, decks, target, *, cards=None):
    volume.verify_coverage(out, row, target, specialist=row["train_recipe"]["hog26_only"])
    target = volume.validate(row, target)
    epoch = row["epoch"]
    ppo_data, cross_data = row["reinforcement"], row["duels"]
    runtime = ppo_data["runtime"]
    offline = row["train_recipe"].get("arena") == "fl16-offline"
    config = row["train_recipe"].get("parallel_arena")
    if config is not None and (not offline or config not in PARALLEL_RECIPES):
        raise ValueError("并行博弈配方不符")
    width = config["width"] if config else 4
    if "ladder" in row["train_recipe"]:
        from . import ladder
        return ladder.validate(out, row, cards, width, target)
    if (ppo_data["updates"] != (target + width - 1) // width or ppo_data["steps"] < ppo_data["updates"]
            or ppo_data["decisions"] < 2 * target):
        raise ValueError("PPO 更新数量不足")
    seeds = set()
    executed = []
    for i, game in enumerate(volume.read(out, ppo_data["journal"], f"ppo-{epoch}.jsonl.gz")):
        if offline:
            verify_cadence(game, config)
            arena_runtime.verify_trace(out, game)
        rl.validate({"reinforcement": dict(ppo_data, matches=1, games=[game])})
        if i % width == 0:
            executed.append(0)
        executed[-1] += game["executed"]
        seeds.add(game["seed"])
    if len(seeds) != target:
        raise ValueError("PPO 缺局或重复种子")
    if ppo_data["recipe"] in (rl.V2_RECIPE, rl.RECIPE):
        validate_batches(ppo_data, executed, width, offline=offline)
    seeds.clear()
    pool = set(decks)
    seen = set()
    plays = count = 0
    totals = duel.summary([])
    players = cross_data["players"]
    if ppo_data["recipe"] == rl.RECIPE and any(p.get("gate") != "trained" for p in players.values()):
        raise ValueError("交叉博弈缺少已训练出牌门的记录")
    expected_recipe = duel.RECIPE if ppo_data["recipe"] in (rl.V2_RECIPE, rl.RECIPE) else duel.LEGACY_RECIPE
    if (cross_data["recipe"] != expected_recipe or cross_data["runtime"] != runtime
            or set(players) != {"general", "hog"} or players["general"]["sha256"] == players["hog"]["sha256"]
            or any(k != p["role"] or len(p["sha256"]) != 64 or not 0 <= p["joint"] <= 1
                   or not math.isfinite(p["loss"]) for k, p in players.items())):
        raise ValueError("双模型参赛者或环境不符")
    for i, game in enumerate(volume.read(out, cross_data["journal"], f"duel-{epoch}.jsonl.gz")):
        if offline:
            verify_cadence(game, config)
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
