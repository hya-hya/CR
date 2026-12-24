import torch as t
from torch import nn
from torch.nn import functional as F

D = 192
cuts = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    12,
    16,
    20,
    25,
    30,
    36,
    44,
    54,
    66,
    80,
    96,
    116,
    140,
    170,
    205,
    250,
    310,
    390,
    500,
    650,
    900,
    1300,
    2000,
]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * 3))
        self.o = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(approximate="tanh"), nn.Linear(4 * D, D))

    def forward(self, x):
        b, l, _ = x.shape
        q, k, v = self.q(x).view(b, l, 3, 3, 64).permute(2, 0, 3, 1, 4).unbind()
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, l, D))
        return x + self.ff(x)


def prefix_rotation(history, player, *, with_cells=False):
    """按指定阵营获取每个历史前缀的轮转和可见落点。"""
    card, owner = history[..., 0].long(), history[..., 1]
    cells = None
    valid = (card >= 2) & (owner == player)
    count = valid.cumsum(1, dtype=t.int32).unsqueeze(-1)
    stamps = count.new_zeros((*card.shape, 124))
    # 编码高位为出牌序号，低位为可见格编号。同一张牌的新记录总比旧记录大。
    stamp = count
    if with_cells:
        stamp = count * 577 + history[..., 2:3].int()
    stamps.scatter_(2, card.unsqueeze(-1), stamp * valid.unsqueeze(-1))
    last = stamps.cummax(1).values
    if with_cells:
        cells = last % 577
        last = last // 577
    return t.where(last > 0, (count - last + 1).clamp_max(16), 0), cells


def rotation_history(history, side, *, with_cells=False):
    """按行动方计算上次出牌距今的轮转步数。0 为未见，1 为刚打出，16 为长尾。"""
    ages, cells = zip(*(prefix_rotation(history, player, with_cells=with_cells) for player in (1, 2)))
    second = (side == 2).unsqueeze(-1)
    age = t.where(second, ages[1], ages[0]).long()
    previous = t.where(second, cells[1], cells[0]) if with_cells else None
    # 返回固定对手的历史，避免预判重算两遍。此项与下一次行动方无关。
    return age, previous, ages[0].long()


def cycle_indices(history, side, *, with_cells=False):
    age, cells, _ = rotation_history(history, side, with_cells=with_cells)
    return (age, cells) if with_cells else age


class PlacementMemory(nn.Module):
    """依据上一次落点与当前上下文修正格子分数，缺失坐标不修正。"""

    def __init__(self):
        super().__init__()
        self.cell = nn.Embedding(577, 96, padding_idx=0)
        self.context = nn.Linear(D, 96)
        self.grid = nn.Linear(96, 576, bias=False)
        self.repeat = nn.Linear(D, 1)
        for param in (self.grid.weight, self.repeat.weight, self.repeat.bias):
            nn.init.zeros_(param)

    def forward(self, context, previous):
        memory = self.cell(previous) * t.sigmoid(self.context(context))
        scores = self.grid(memory)
        bonus = self.repeat(context) * (previous > 0).unsqueeze(-1)
        return scores.scatter_add(-1, (previous - 1).clamp_min(0).long().unsqueeze(-1), bonus.to(scores.dtype))


class RotationContext(nn.Module):
    """从公开牌序学习新牌与旧牌的相对分数，不把轮转距离当成合法性判据。"""

    def __init__(self):
        super().__init__()
        self.count = nn.Embedding(9, 128)
        self.state = nn.Linear(248, 128)
        self.context = nn.Linear(D, 128)
        self.output = nn.Linear(128, 124 + 17)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, u, ages):
        seen = ages > 0
        count = seen.sum(-1).clamp_max(8)
        # 分开编码已展示的牌和最近四次打出的牌，允许模型学习特殊轮转。
        flags = t.cat((seen, seen & (ages <= 4)), -1).to(u.dtype)
        x = self.count(count) + self.state(flags) + self.context(u)
        card, cycle = self.output(F.silu(x)).split((124, 17), -1)
        correction = card + cycle.gather(-1, ages)
        return correction.masked_fill(t.arange(124, device=u.device) < 2, 0)


def confidence_head():
    with t.random.fork_rng(devices=[]):
        layers = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 124))
        nn.init.zeros_(layers[2].weight)
        nn.init.zeros_(layers[2].bias)
        return layers


class Policy(nn.Module):
    def __init__(self, *, placement_memory=False, rotation_context=False, confidence=False):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n, D) for n in [124, 3, 577, 301, 32, 288])
        self.net = nn.Sequential(*[Block() for _ in range(5)], nn.LayerNorm(D))
        self.side = nn.Linear(D, 3)
        self.s = nn.Embedding(3, D)
        self.c = nn.Embedding(124, D)
        self.card = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 124))
        self.other = nn.Sequential(nn.Linear(D, 2 * D), nn.SiLU(), nn.Linear(2 * D, 608))

        # 从零偏置开始，按上下文学习各轮转间隔的修正，不硬编码禁出规则。
        self.cycle = nn.Linear(D, 17)
        nn.init.zeros_(self.cycle.weight)
        nn.init.zeros_(self.cycle.bias)

        # 只使用行动方此前展示过的牌。集合分支学习卡组搭配，轮转分支保留顺序信息。
        self.deck = nn.Sequential(nn.Linear(124, D), nn.SiLU(), nn.Linear(D, 124))
        nn.init.zeros_(self.deck[-1].weight)
        nn.init.zeros_(self.deck[-1].bias)

        self.placement = PlacementMemory() if placement_memory else None
        self.rotation = RotationContext() if rotation_context else None
        self.confidence = confidence_head() if confidence else None

    @classmethod
    def from_weights(cls, weights):
        model = cls(
            placement_memory="placement.cell.weight" in weights,
            rotation_context="rotation.count.weight" in weights,
            confidence="confidence.0.weight" in weights,
        )
        model.load_state_dict(weights)
        return model

    def encode(self, x):
        return self.net(
            sum(m(i) for m, i in zip(self.emb, x.unbind(-1))).to(
                self.side.weight.dtype if not t.is_autocast_enabled() else t.bfloat16
            )
        )

    def predict(self, history, side, card):
        outputs, ages, _ = self.predict_encoded(self.encode(history), history, side, card)
        return outputs, ages

    def predict_encoded(self, h, history, side, card):
        ages, cells, enemy = rotation_history(history, side, with_cells=self.placement is not None)
        previous = None if cells is None else cells.gather(-1, card.long().unsqueeze(-1)).squeeze(-1)
        return self.heads(h, side, card, ages, previous), ages, enemy

    def card_scores(self, u, ages):
        scores = self.card(u) + self.cycle(u).gather(-1, ages)
        scores = scores + self.deck((ages > 0).to(u.dtype))
        if self.rotation is not None:
            scores = scores + self.rotation(u, ages)
        return scores

    def heads(self, h, s, c, ages, previous=None):
        u = h + self.s(s)
        scores = self.card_scores(u, ages)
        if self.confidence is not None:
            adjustment = self.confidence(u).clamp(-.5, .25)
            active = (s == 2).unsqueeze(-1) & (t.arange(124, device=u.device) >= 2)
            scores = scores + adjustment * active
        context = u + self.c(c)
        gap, grid = self.other(context).split([32, 576], -1)
        if self.placement is not None:
            grid = grid + self.placement(context, previous)
        return self.side(h), scores, gap, grid
