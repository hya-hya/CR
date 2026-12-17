"""速猪原生局势策略。采样与 PPO 共用同一个条件分布，历史回放不补造战场。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .hog26 import DECK, PRIOR
from .model import D
from .training_core import ops

BOARD = 82
RECIPE = dict(version=1, board=BOARD, past_windows=12, windows=1, prior_decay=.25,
              lr=.0015, exploration_logit=-2.75, mirror_logit=-2.75)
LADDER_RECIPE = dict(RECIPE, version=2, prior_decay=.025, lr=.0007)
PACE_RECIPE = dict(LADDER_RECIPE, version=3, lr=.0002, sigma=3., gain=.9)


class Tactics(nn.Module):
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
        for layer in (self.action, self.place[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.action.bias[2] = RECIPE["exploration_logit"]
            self.place[-1].bias[0] = RECIPE["mirror_logit"]

    def forward(self, board, elixir, h, logits):
        hand = self.hand(board[:, 2:6].long()).sum(1)
        hp = board[:, 6:12].float()
        forces = board[:, 18:].float()
        context = torch.cat((board[:, :1] / 6000., torch.log1p(board[:, 1:2].float()) / 5., elixir,
                             hand, hp / 4000., hp / board[:, 12:18].clamp_min(1),
                             torch.log1p(forces[:, ::2]), torch.log1p(forces[:, 1::2] / 1000.),
                             self.history(h)), dim=1)
        z = self.encode(context)
        gate, value, mix, residual = self.action(z).split((1, 1, 1, 124), 1)
        # 在合法牌上混入可学习分布，避免旧策略极低概率的牌一直收不到梯度。
        # 两个 -inf 的 logaddexp 反传未定义，先在有限域计算，再严格恢复掩码。
        blocked = logits.isneginf()
        prior = logits.log_softmax(1).masked_fill(blocked, 0.)
        uniform = (~blocked).sum(1, keepdim=True).float().log().neg()
        scores = torch.logaddexp(prior, mix + uniform) + residual
        return scores.masked_fill(blocked, -torch.inf), gate[:, 0], value[:, 0], z

    def grid(self, z, u, previous, cards, legal, weights):
        # 横向镜像提供另一侧的候选。最终归一化之前重新应用当前原生合法格。
        base = ops().placement(u, previous, cards, torch.ones_like(legal), weights)
        mirror = base.view(-1, 32, 18).flip(2).flatten(1)
        delta = self.place(torch.cat((z, self.card(cards)), dim=1))
        return (torch.logaddexp(base, mirror + delta[:, :1]) + delta[:, 1:]).masked_fill(~legal, -torch.inf)

    def score(self, heads, parts, board, elixir, cards, played, cells, legal, weights, *, shift=None):
        logits, h, u, previous = parts
        scores, gate, value, z = self(board, elixir, h, logits)
        gate = gate + heads.gate(torch.cat((h, elixir), 1)).squeeze(1)
        if shift is not None:
            gate = gate + shift
        value = value + heads.value(h).squeeze(1)
        logp = F.logsigmoid(torch.where(cards != 0, gate, -gate))
        if played.numel():
            chosen = cards[played]
            prior = None if previous is None else previous[played]
            grid = self.grid(z[played], u[played], prior, chosen, legal, weights)
            extra = (scores[played].log_softmax(1).gather(1, chosen[:, None])
                     + grid.log_softmax(1).gather(1, cells[:, None]))
            logp = logp.index_add(0, played, extra[:, 0])
        return logp, value


def configure(model, heads, parent):
    """旧权重未保存单元编号，首次迁移须按落点和增益唯一匹配，后续使用已绑定编号。"""
    if parent.get("hog26_prior") != PRIOR or not parent["metrics"]["train_recipe"].get("hog26_only"):
        raise ValueError("局势策略需要已校准的速猪专精父模型")
    if "hog26_tactics" in parent:
        return dict(parent["hog26_tactics"], start=parent["metrics"]["reinforcement"]["prior_end"])
    output = model.other[2].weight.detach()
    units = []
    for name in DECK:
        _, x, y, gain = PRIOR["cards"][name]
        target = 32 + 18 * y + x
        found = ((output.argmax(0) == target) & ((output[target] - gain / 3).abs() < .01)).nonzero()
        if found.numel() != 1:
            raise ValueError(f"无法唯一识别 {name} 的初始落点单元")
        units.append(found.item())
    if len(set(units)) != len(DECK):
        raise ValueError("初始落点单元重复")
    heads.tactics = Tactics().to(output.device)
    return dict(recipe=RECIPE, units=units, start=1.)


def remaining(config, epoch, fraction):
    return max(0., config["start"] - config["recipe"]["prior_decay"] * (epoch - 1 + fraction))


def snapshot(heads):
    return nn.utils.parameters_to_vector(heads.tactics.parameters()).detach()


@torch.no_grad()
def decay(model, heads, cards, config, amount):
    """只扣除已知初始增量。训练产生的偏移、隐层与优化器动量全部保留。"""
    if not 0 <= amount <= RECIPE["prior_decay"]:
        raise ValueError("人工初值衰减越界")
    for key, unit in zip(DECK, config["units"], strict=True):
        offset, x, y, gain = PRIOR["cards"][key]
        model.card[2].bias[cards.index(key) + 1].sub_(amount * offset)
        model.other[2].weight[32 + 18 * y + x, unit].sub_(amount * gain / 3)
    heads.gate.weight[0, -1].sub_(amount * 10 * PRIOR["slope"])
    heads.gate.bias.add_(amount * PRIOR["slope"] * PRIOR["reserve"])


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
        if (config["start"] != 0 or units or config.get("clean") != neural.CLEAN
                or config.get("baseline") != neural.BASELINE or not config.get("examples")
                or len(config.get("warm_sha256", "")) != 64
                or any("hog26_prior" in item or "hog26_prior_applied" in item for item in (recipe, state))
                or recipe.get("general_sha256") != neural.BASELINE or not recipe.get("hog26_only")):
            raise ValueError("纯神经策略包含人工初值或训练来源不符")
    elif (config["recipe"] not in valid or not 0 <= config["start"] <= 1
            or len(units) != len(set(units)) or len(units) != len(DECK)
            or any(type(i) is not int or not 0 <= i < 384 for i in units)
            or not recipe.get("hog26_only") or state.get("hog26_prior") != PRIOR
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
