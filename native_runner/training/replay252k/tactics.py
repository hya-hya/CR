"""速猪原生局势策略。采样与 PPO 共用同一个条件分布，历史回放不补造战场。"""

import math

from torch import nn

from .hog26 import DECK, historical_prior
from .model import D

BOARD = 82
RECIPE = dict(version=1, board=BOARD, past_windows=12, windows=1, prior_decay=.25,
              lr=.0015, exploration_logit=-2.75, mirror_logit=-2.75)
LADDER_RECIPE = dict(RECIPE, version=2, prior_decay=.025, lr=.0007)
PACE_RECIPE = dict(LADDER_RECIPE, version=3, lr=.0002, sigma=3., gain=.9)


class HistoricalWeights(nn.Module):
    """仅核对旧权重形状，不提供推理接口。"""

    def __init__(self):
        super().__init__()
        # 只纳入本侧手牌，当前时钟和圣水，双方塔和实体，以及因果历史。
        self.hand = nn.Embedding(124, 16, padding_idx=0)
        self.history = nn.Linear(D, 24)
        self.encode = nn.Sequential(nn.Linear(3 + 16 + 12 + 64 + 24, 96), nn.LayerNorm(96), nn.SiLU(),
                                    nn.Linear(96, 64), nn.SiLU())
        self.action = nn.Linear(64, 3 + 124)
        self.card = nn.Embedding(124, 32)
        self.place = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 577))


def remaining(config, epoch, fraction):
    return max(0., config["start"] - config["recipe"]["prior_decay"] * (epoch - 1 + fraction))


def snapshot(heads):
    return nn.utils.parameters_to_vector(heads.tactics.parameters()).detach()


def verify(state, row):
    config = state.get("hog26_tactics")
    recipe = row.get("train_recipe", {})
    if config != recipe.get("hog26_tactics"):
        raise ValueError("局势策略与训练记录不符")
    if config is None:
        return
    units = config["units"]
    valid = (LADDER_RECIPE, PACE_RECIPE) if "ladder" in recipe else (RECIPE,)
    from . import neural

    if "champion" in config:
        from . import champion
        if (config["recipe"] != neural.RECIPE or config["champion"] != champion.RECIPE
                or not config.get("sequence") or not config.get("towers")):
            raise ValueError("终极冠军神经策略配方不符")
    if config["recipe"] == neural.RECIPE:
        if "direct_parent" in config:
            valid_source = (all(isinstance(config.get(key), str) and len(config[key]) == 64
                                and all(char in "0123456789abcdef" for char in config[key])
                                for key in ("direct_parent", "baseline"))
                            and state.get("parent_sha256", config["direct_parent"]) == config["direct_parent"]
                            and config.get("sequence") is True and config.get("towers") is True
                            and not {"warm_sha256", "clean", "examples", "search"}.intersection(config))
        else:
            valid_source = (config.get("clean") == neural.CLEAN and config.get("baseline") == neural.BASELINE
                            and config.get("examples") and len(config.get("warm_sha256", "")) == 64)
        if (config["start"] != 0 or units or not valid_source
                or any("hog26_prior" in item or "hog26_prior_applied" in item for item in (recipe, state))
                or recipe.get("general_sha256") != config["baseline"] or not recipe.get("hog26_only")):
            raise ValueError("纯神经策略包含人工初值或训练来源不符")
    elif (config["recipe"] not in valid or not 0 <= config["start"] <= 1
            or len(units) != len(set(units)) or len(units) != len(DECK)
            or any(type(i) is not int or not 0 <= i < 384 for i in units)
            or not recipe.get("hog26_only") or not historical_prior(state.get("hog26_prior"))
            or state.get("hog26_prior_applied") is not False):
        raise ValueError("局势策略配方或人工初值不符")
    if "reinforcement" in row:
        data = row["reinforcement"]
        done = 0
        for batch in data["batches"]:
            done += batch["matches"]
            if (batch.get("prior") != remaining(config, row["epoch"], done / data["matches"])
                    or not math.isfinite(batch.get("tactics_delta", math.nan)) or batch["tactics_delta"] <= 0):
                raise ValueError("局势策略缺少有效更新或初值衰减记录")
        if (done != data["matches"] or data.get("prior_end") != remaining(config, row["epoch"], 1)
                or recipe.get("arena") != "fl16-offline"):
            raise ValueError("局势策略轮次记录不符")
