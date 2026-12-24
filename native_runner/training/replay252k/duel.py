"""固定验证集选出的两种策略交手。保留历史异策略学习记录的复核。"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from native_runner.royaleapi_replay import resolve_native_card

from . import reinforcement as rl
from .hog26 import DECK
from .model import Policy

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
