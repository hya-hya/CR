"""终极冠军卡组的固定分区、随机换边排程和独立验收。"""

from collections import Counter, defaultdict
import csv
import hashlib
import io

import numpy as np

from . import duel, volume

SOURCE = duel.ROOT / "artifacts/ladder16/il1115/candidate-100/decks.csv"
LEGACY_RECIPE = dict(version=1, source="IL_Replay_1115/Ultimate Champion",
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


LEGACY_MIRROR = dict(version=1, matchup="hog26_vs_hog26", tower=159000000, forms="base", min_wins=400)
# 镜像至少八成，天梯严格超过八成。平局同样计入分母。
MIRROR = dict(LEGACY_MIRROR, version=2, matches=volume.EVAL_GAMES, min_wins=(4 * volume.EVAL_GAMES + 4) // 5)
RECIPE = dict(LEGACY_RECIPE, version=2, matches=volume.EVAL_GAMES, min_wins=4 * volume.EVAL_GAMES // 5 + 1)
DECK_CROSS = dict(version=1, matchup="hog26_vs_train_deck_pool",
                  source_sha256=RECIPE["sha256"], split_seed=RECIPE["split_seed"],
                  train_decks=95, holdout_decks=32, tower=159000000, forms="base")

def mirror_stage(recipe, cross):
    """多卡组轮保持镜像自博弈，只有交叉阶段使用训练卡组。"""
    if recipe == DECK_CROSS:
        return not cross
    return recipe in (MIRROR, LEGACY_MIRROR)



def evaluation_recipe(target, *, mirror):
    if target == volume.EVAL_GAMES:
        return MIRROR if mirror else RECIPE
    if target == volume.LEGACY_EVAL_GAMES:
        return LEGACY_MIRROR if mirror else LEGACY_RECIPE
    raise ValueError("未知独立评估配额")


def verdict(stats, *, target=volume.EVAL_GAMES, mirror=False):
    recipe = evaluation_recipe(target, mirror=mirror)
    wins, draws, losses = (stats[k] for k in ("hog_wins", "draws", "general_wins"))
    if any(type(n) is not int or n < 0 for n in (wins, draws, losses)) or wins + draws + losses != target:
        raise ValueError("缺少完整换边评估")
    return dict(wins=wins, matches=target, win_rate=wins / target, passed=wins >= recipe["min_wins"])


def schedule(cards, seed, cross, epoch, *, mirror=False, target=volume.ARENA_GAMES):
    from .round_games import fixtures

    rng = np.random.default_rng(seed + (2**34 if cross else 2**33) + (epoch - 1) * 2**36)
    return [(d, int(s) + 1, o) for d, s, owners in fixtures([duel.HOG] if mirror else pool(cards, "train"), target, rng, epoch)
            for o in owners]


def perturbations(recipe, count, seed, epoch, cross, start):
    """只用于重算旧日志的扰动记录。"""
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
    """只用于核对旧日志，不写入模型。"""
    if len(games) != len(hog) or not len(games) or len(games) % 2:
        raise ValueError("时机探索与终局不符")
    rewards = np.asarray([g["result"][g["hog_owner"]] for g in games])
    return float(recipe["gain"] * (rewards * hog / recipe["sigma"]).mean())


def validate(out, row, cards, width, target):
    import math
    from . import arena_runtime, reinforcement as rl, round_games, tactics

    cfg = row["train_recipe"]
    epoch = row["epoch"]
    from . import neural
    mirror = cfg["hog26_tactics"]["recipe"] == neural.RECIPE
    mixed = cfg["ladder"] == DECK_CROSS
    if row["reinforcement"]["recipe"] == rl.RECIPE and (not mirror or "direct_parent" not in cfg["hog26_tactics"]):
        raise ValueError("新训练必须记录纯神经父模型")
    if (cfg["ladder"] not in ((MIRROR, LEGACY_MIRROR, DECK_CROSS) if mirror else (RECIPE, LEGACY_RECIPE)) or not cfg["hog26_only"] or cfg["arena"] != "fl16-offline"
            or cfg.get("parallel_arena") not in round_games.PARALLEL_RECIPES
            or row["reinforcement"]["runtime"] != row["duels"]["runtime"]):
        raise ValueError("天梯训练环境或配方不符")
    for cross, stage in enumerate(("ppo", "duel")):
        data = row["duels" if cross else "reinforcement"]
        frozen = data["frozen_general"]
        if (data["matches"] != target or data["recipe"] not in (rl.V2_RECIPE, rl.RECIPE)
                or data["recipe"] != row["reinforcement"]["recipe"]
                or data["updates"] != (target + width - 1) // width
                or (cross and (frozen["role"] != ("baseline" if mirror and not mixed else "general") or frozen["sha256"] != cfg["general_sha256"]))
                or (not cross and frozen is not None)):
            raise ValueError("天梯训练批次或对手不符")
        games = list(volume.read(out, data["journal"], f"{stage}-{epoch}.jsonl.gz"))
        if len(games) != target or any(data[k] != n for k, n in duel.summary(games).items()):
            raise ValueError("天梯胜负统计不符")
        executed = []
        for i, (g, expected) in enumerate(zip(games, schedule(cards, cfg["seed"], cross, epoch, mirror=mirror_stage(cfg["ladder"], cross), target=target), strict=True)):
            if ((tuple(g["deck"]), g["seed"], g["hog_owner"]) != expected or len(g["plays"]) != 2
                    or min(g["plays"]) < 1 or sum(g["plays"]) != g["executed"]):
                raise ValueError("天梯牌组、换边或原生执行数量不符")
            round_games.verify_cadence(g, cfg["parallel_arena"])
            arena_runtime.verify_trace(out, g)
            rl.validate({"reinforcement": dict(data, games=[g], matches=1)})
            if i % width == 0:
                executed.append(0)
            executed[-1] += g["plays"][g["hog_owner"]] if cross else g["executed"]
        round_games.validate_batches(data, executed, width, offline=True)
        if cfg.get("post_tower_focus"):
            from .batch_games import POST_TOWER_RECIPE

            if cfg["post_tower_focus"] != POST_TOWER_RECIPE:
                raise ValueError("未知破塔后训练配方")
            for stage_batch in data["batches"]:
                if not (0 <= stage_batch["post_tower_plays"] <= stage_batch["post_tower_decisions"] <= stage_batch["decisions"]
                        and stage_batch["post_tower_plays"] <= stage_batch["plays"]):
                    raise ValueError("破塔后的学习样本数量不符")
        recipe = cfg["hog26_tactics"]["recipe"]
        if mirror and (any("gate_shifts" in game for game in games)
                       or any("pace_step" in batch for batch in data["batches"])):
            raise ValueError("纯神经训练记录含人为时机扰动")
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
