"""特殊形态策略。只从原生局势和己方可用动作学习，不给技能、卡牌或落点设奖励。"""
import torch
from torch import nn

from fl_royale.on_device.python.skill_policy import RESIDUALS

from . import neural, tactics

EXTRA = 112
VERSION = 1
EXPANSION = "fl16-residual-256-384.v1"


def residual(name):
    inputs, hidden, outputs = RESIDUALS[name]
    branch = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs, bias=False))
    nn.init.zeros_(branch[-1].weight)
    return branch


def expand(state, parent_sha):
    """保留原模型和随机流，首次扩容时只初始化新分支。"""
    heads = state["rl_heads"]
    if "policy_expansion" in state:
        if state["policy_expansion"] != EXPANSION:
            raise ValueError("未知的策略扩容版本")
        return state
    if (state.get("skill_version") != VERSION or "forms.decision.weight" not in heads
            or "forms.place.2.weight" not in heads or any("_residual." in k for k in heads if k.startswith("forms."))):
        raise ValueError("父模型缺少技能策略或含未登记的扩容权重")
    extra = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2662026)
        for name in RESIDUALS:
            branch = residual(name)
            extra.update({f"forms.{name}.{k}": v for k, v in branch.state_dict().items()})
    return dict(state, rl_heads={**heads, **extra}, policy_expansion=EXPANSION, expansion_parent_sha=parent_sha)


class Forms(nn.Module):
    """同一局势编码驱动时机、技能、普通牌与特殊形态落点。"""

    def __init__(self, *, expanded=False):
        super().__init__()
        self.identity = nn.Embedding(3 * 124, 12, padding_idx=0)
        self.equipment = nn.Embedding(124, 12, padding_idx=0)
        self.scene = nn.Sequential(nn.Linear(64 + 48 + 36 + 9 + 96, 128), nn.LayerNorm(128), nn.SiLU(),
                                   nn.Linear(128, 64), nn.SiLU())
        self.decision = nn.Linear(64, 3 + 124)
        self.place = nn.Sequential(nn.Linear(76, 96), nn.SiLU(), nn.Linear(96, 576))
        self.expanded = expanded
        if expanded:
            for name in RESIDUALS:
                setattr(self, name, residual(name))
        # 继承已训练的出牌和落点分布，新增分支不含针对单张卡的初始偏好。
        for layer in (self.decision, self.place[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, board, extra, context, gate, scores, value):
        ids = board[:, 2:6].long() + 124 * extra[:, :4].long()
        hand = self.identity(ids)
        equipped = self.equipment(extra[:, 4:7].long())
        status = extra[:, 7:16].float()
        status = torch.cat((status[:, :2] / 15, status[:, 2:3] / 18000, status[:, 3:4] / 32000,
                            status[:, 4:6] / 4000, status[:, 6:7] / 10, status[:, 7:8] / 1000, status[:, 8:]), 1)
        features = torch.cat((context, hand.flatten(1), equipped.flatten(1), status,
                              torch.log1p(extra[:, 16:].float() / 1000)), 1)
        z = self.scene(features)
        output = self.decision(z)
        if self.expanded:
            output = output + self.decision_residual(z)
        # 0 等待，1 施法，2..123 出牌。施法不占轮转，不产生虚构的目标格。
        legal = torch.isfinite(scores[:, 2:]).any(1)
        logits = scores[:, 2:] + output[:, 5:]
        normal = torch.where(legal[:, None], logits, 0.).log_softmax(1)
        normal = (normal + (gate + output[:, 0])[:, None]).masked_fill(~legal[:, None], -torch.inf)
        cast = (gate + output[:, 1]).masked_fill(extra[:, 15] != 1, -torch.inf)
        joint = torch.cat((torch.zeros_like(cast[:, None]), cast[:, None], normal), 1)
        return joint, value + output[:, 2], z, hand

    def grid(self, z, hand, board, cards):
        selected = (board[:, 2:6] == cards[:, None]).unsqueeze(2)
        hidden = self.place[1](self.place[0](torch.cat((z, (hand * selected).sum(1)), 1)))
        grid = self.place[2](hidden)
        return grid + self.place_residual(hidden) if self.expanded else grid

    def score(self, heads, batch, parts, lanes, inverse, index, played, legal):
        logits, h, u, previous = parts
        hist = neural.public_events(batch.history[lanes], inverse, batch.positions[index])
        row = batch.board[index]
        board = torch.cat((row[:, :tactics.BOARD], hist), 1)
        elixir = batch.elixir[index]
        scores, dg, dv, context = heads.tactics(board, elixir, h, logits)
        gate = heads.gate(torch.cat((h, elixir), 1)).squeeze(1) + dg
        value = heads.value(h).squeeze(1) + dv
        joint, value, z, hand = self(board, row[:, tactics.BOARD:], context, gate, scores, value)
        cards = batch.cards[index]
        logp = joint.log_softmax(1).gather(1, cards[:, None]).squeeze(1)
        if played.numel():
            pos = index[played]
            chosen = cards[played]
            grid = heads.tactics.grid(context[played], u[played], previous[played], chosen,
                                      batch.legal[legal], batch.weights)
            grid = grid + self.grid(z[played], hand[played], board[played], chosen)
            extra = grid.log_softmax(1).gather(1, batch.cells[pos, None]).squeeze(1)
            logp = logp.index_add(0, played, extra)
        return logp, value
