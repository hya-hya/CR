"""固定验证集选出的两种策略交手。异策略轨迹只做独立的回报加权学习。"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from native_runner.match_factory import MatchConfig
from native_runner.royaleapi_replay import resolve_native_card

from . import reinforcement as rl
from .hog26 import DECK
from .model import Policy
from .training_core import ops

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "artifacts/ppo/deck_pool.json"
POOL_SHA = "234d3ea4c49840601db430c09571a1c0cb57be24c1c887ede81664c72acc7bc3"
HOG = tuple(resolve_native_card(key).card_id for key in DECK)
# 当前事件策略只采样普通部署，不把主动技能或镜像当作普通牌。
EXCLUDED = {"mirror", "archer-queen", "boss-bandit", "goblinstein", "golden-knight",
            "little-prince", "mighty-miner", "monk", "skeleton-king"}
LEGACY_RECIPE = dict(version=1, pool_sha256=POOL_SHA, ranking="mobile_joint", lr=1e-6, batch=64,
                     transfer="terminal_weighted_cards_and_cells", tower=159000000)
RECIPE = dict(LEGACY_RECIPE, version=2, transfer="paired_role_balanced_cards_and_cells")


def pool(cards):
    raw = POOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != POOL_SHA:
        raise ValueError("对战卡组池摘要不符")
    allowed = {resolve_native_card(k).card_id for k in cards[1:] if k not in EXCLUDED}
    decks = {}
    for item in json.loads(raw)["decks"]:
        ids = tuple(item["card_ids"])
        key = frozenset(ids)
        if (len(ids) == len(key) == 8 and key <= allowed and key != set(HOG)
                and item["tower_troop_id"] == RECIPE["tower"] and item["form_availability"] == [0] * 8):
            decks.setdefault(key, ids)
    return list(decks.values())


def schedule(decks, count, rng):
    if not 2 <= count <= len(decks):
        raise ValueError("每轮对战至少两套不同卡组，且不能超过可用卡组数")
    # 优先选择与本轮已有卡组重叠最少的组合，平分时按随机顺序。
    available = [decks[i] for i in rng.permutation(len(decks))]
    chosen = []
    overlap = [0] * len(available)
    for _ in range(count):
        index = min(range(len(overlap)), key=overlap.__getitem__)
        deck = available[index]
        chosen.append(deck)
        cards = set(deck)
        overlap = [max(score, len(cards.intersection(other))) for score, other in zip(overlap, available)]
    return chosen


def pick(rows):
    pair = {}
    for role in ("general", "hog"):
        options = [row for row in rows if row["role"] == role]
        if not options or not all(0 <= row["joint"] <= 1 and math.isfinite(row["loss"]) for row in options):
            raise ValueError("缺少同口径的全卡组或速猪验证记录")
        pair[role] = min(options, key=lambda row: (-row["joint"], row["loss"], row["sha256"]))
    if pair["general"]["sha256"] == pair["hog"]["sha256"]:
        raise ValueError("两侧不得使用同一份权重")
    return pair


@dataclass
class Entrant:
    model: Policy
    heads: rl.Heads
    info: dict


def load_players(ranking, root, cards, tags, partitions, device):
    from . import train as t

    report = json.loads(ranking.read_text())
    if report["data_sha256"] != t.DATA_SHA:
        raise ValueError("对战排名的训练缓存不匹配")
    rows = list(report["candidates"])
    for row in rows:
        scores = row["scores"]
        if (set(scores) != set(t.MOBILE_SCENARIOS) or any(not 0 <= score <= 1 for score in scores.values())
                or row["joint"] != sum(scores[k] for k in t.MOBILE_SCENARIOS) / len(scores)):
            raise ValueError("双模型排名场景或分数不符")
    # 新常规训练和专精续训已在四种场景验证，直接纳入下一次启动的选优。
    indexed = {row["sha256"] for row in rows}
    for path in sorted(root.glob("*/selection.json")):
        if not (path.parent / "best.pt").exists():
            continue
        selected = json.loads(path.read_text())
        if selected["sha256"] in indexed:
            continue
        state, sha = t.load_checkpoint(path.parent, cards, verify_report=False)
        metrics = state["metrics"]
        recipe = metrics.get("train_recipe", {})
        if recipe.get("fresh_holdout") is not None or recipe.get("scenarios") != t.MOBILE_SCENARIOS:
            continue
        t.verify_selection(path.parent)
        t.verify_partitions(path.parent, tags, partitions)
        hog = recipe.get("hog26_only", False)
        dev = (metrics["hog26"] if hog else metrics)["dev"]
        rows.append(dict(path=str(path.parent.resolve()), sha256=sha, role="hog" if hog else "general",
                         joint=t.mobile_joint(dev), loss=dev["mobile"]["card_nll"] + dev["mobile"]["cell_nll"]))
    players = {}
    for role, row in pick(rows).items():
        run = Path(row["path"])
        t.verify_selection(run)
        t.verify_partitions(run, tags, partitions)
        state, sha = t.load_checkpoint(run, cards, verify_report=False)
        recipe = state["metrics"].get("train_recipe", {})
        if (sha != row["sha256"] or bool(recipe.get("hog26_only")) != (role == "hog")
                or recipe.get("fresh_holdout") is not None):
            raise ValueError("参赛权重或训练类型与排名不符")
        policy = Policy.from_weights(state["weights"]).to(device).eval().requires_grad_(False)
        heads = rl.restore(state).to(device).eval().requires_grad_(False)
        info = dict(row, gate="trained" if "rl_heads" in state else "legacy_fixed")
        players[role] = Entrant(policy, heads, info)
    return players


def paired_log_weights(counts, outcomes):
    """逐组、逐选手分配相同总权重，同一选手换边两局按终局回报的指数分配。"""
    counts = np.asarray(counts)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    if (counts.ndim != 1 or counts.shape != outcomes.shape or not len(counts) or len(counts) % 2
            or counts.dtype.kind not in "iu" or (counts < 1).any() or not np.isin(outcomes, [-1, 0, 1]).all()
            or (outcomes[::2] != -outcomes[1::2]).any()):
        raise ValueError("交叉博弈缺少双边执行记录或零和终局")
    # 原始顺序是首局双方、换边局双方。倒序恰好对应同一选手的另一局。
    weights = -np.log(counts.astype(np.float64))
    end = len(counts) // 4 * 4
    pair = outcomes[:end].reshape(-1, 4)
    weights[:end] += (pair - np.logaddexp(pair, pair[:, ::-1])).ravel()
    # 历史奇数排程的单局尾部没有另一局，按半组计入。常规 500 局不会进入这里。
    weights[end:] -= math.log(2)
    return np.repeat(weights, counts)


def transfer(model, optimizer, trajectories, rng):
    """只对已采样的出牌做条件选牌与落点回归，等待门和价值头不接收异策略梯度。"""
    size = RECIPE["batch"]
    total = 0.
    steps = 0
    lanes, results = zip(*trajectories, strict=True)
    log_weights = paired_log_weights(list(map(len, lanes)), results)
    rows = [row for lane in lanes for row in lane]
    batch = rl.RolloutBatch(model, rows)
    weights = next(model.parameters()).new_tensor(log_weights)
    # 串行路径按出牌随机切片，保留整批的归一化分母，避免小批内二次改变选手占比。
    importance = np.exp(log_weights)
    importance /= importance.mean()
    for ids, index in batch.minibatches(size, rng):
        logits, _, u, previous = batch.policy(model, ids, index, share=RECIPE.get("share_prefix", False))
        # 只对合法牌归一化，不经过出牌门。
        loss = ops().transfer_loss(logits, u, previous, batch.cards[index], batch.cells[index],
                                   batch.legal[index], weights[index], rl.placement_weights(model))
        loss = loss * float(importance[ids].mean())
        if not torch.isfinite(loss):
            raise ValueError("交叉博弈选牌或落点损失异常")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(ids)
        steps += 1
    return dict(steps=steps, loss=total / len(rows), plays=len(rows))


def run(env, runtime, players, decks, count, rng, cards, model, optimizer, *, fixtures=None, actors=None):
    vocab = {resolve_native_card(k).card_id: i for i, k in enumerate(cards[1:], 2)}
    games, samples = [], []
    if fixtures is None:
        seeds = rng.choice(2**31 - 1, size=count, replace=False)
        fixtures = [(deck, seed, (0, 1)) for deck, seed in zip(schedule(decks, count, rng), seeds, strict=True)]
    for deck, seed, owners in fixtures:
        for hog_owner in owners:
            roles = ("general", "hog") if hog_owner else ("hog", "general")
            policies = tuple((players[r].model, players[r].heads) for r in roles)
            match = MatchConfig(deck0=deck if hog_owner else HOG, deck1=HOG if hog_owner else deck,
                                seed=int(seed) + 1, location=15000000)
            pair = tuple(actors[r] for r in roles) if actors else None
            lanes, game = rl.collect(env, None, None, vocab, match, runtime, players=policies, actors=pair)
            plays = [sum(bool(row.card) for row in lane) for lane in lanes]
            if min(plays) < 1:
                raise ValueError("双模型对战缺少一侧的出牌")
            games.append(dict(game, hog_owner=hog_owner, deck=list(deck), plays=plays))
            for owner, lane in enumerate(lanes):
                samples.append(([row for row in lane if row.card], game["result"][owner]))
    # 重新划分的独立保留集可能已被历史模型见过，该实验只记录对战。
    learned = transfer(model, optimizer, samples, rng) if optimizer is not None else None
    return dict(recipe=RECIPE, runtime=runtime, players={k: v.info for k, v in players.items()},
                games=games, transfer=learned, **summary(games))


def summary(games):
    results = [game["result"][game["hog_owner"]] for game in games]
    return dict(hog_wins=results.count(1), draws=results.count(0), general_wins=results.count(-1))


def validate(data, runtime, count, decks, *, fresh=False):
    games = data.get("games", [])
    players = data.get("players", {})
    if (data.get("recipe") not in (RECIPE, LEGACY_RECIPE) or data.get("runtime") != runtime or count < 2 or len(games) != count * 2
            or set(players) != {"general", "hog"} or any(players[k]["role"] != k for k in players)
            or len({p["sha256"] for p in players.values()}) != 2
            or any(len(p["sha256"]) != 64 or not 0 <= p["joint"] <= 1 or not math.isfinite(p["loss"])
                   for p in players.values())):
        raise ValueError("双模型配方、参赛者或对战局数不符")
    available = set(decks)
    seen, seeds = set(), set()
    for a, b in zip(games[::2], games[1::2], strict=True):
        deck = tuple(a["deck"])
        if (deck not in available or frozenset(deck) in seen or a["deck"] != b["deck"]
                or a["seed"] in seeds or a["seed"] != b["seed"] or [a["hog_owner"], b["hog_owner"]] != [0, 1]):
            raise ValueError("对战卡组、种子或换边不符")
        seen.add(frozenset(deck))
        seeds.add(a["seed"])
        for game in (a, b):
            if (game["ticks"] <= 0 or game["executed"] < 2 or not game["reason"]
                    or game["reason"] == "draw_or_unexposed_tiebreak" or len(game["plays"]) != 2
                    or min(game["plays"]) < 1 or sum(game["plays"]) != game["executed"]
                    or game["result"] not in ([-1, 1], [1, -1], [0, 0])):
                raise ValueError("双模型终局或出牌证据缺失")
    if any(data.get(key) != value for key, value in summary(games).items()):
        raise ValueError("双模型胜负统计不符")
    fit = data.get("transfer")
    if fresh:
        if fit is not None:
            raise ValueError("独立保留实验不可学习历史模型的对战轨迹")
    elif (not fit or fit["plays"] != sum(sum(g["plays"]) for g in games)
          or fit["steps"] < 1 or not math.isfinite(fit["loss"])):
        raise ValueError("双模型对战未有效参与训练")
