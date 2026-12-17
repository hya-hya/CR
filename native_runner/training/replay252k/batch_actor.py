"""FL16 同策略批量决策。每个视角只追加已核实的公开事件，缓存仅在一组对局内有效。"""

import torch
from torch.nn import functional as F
from .batch_attention import attend
from .tactics import BOARD

from .training_core import ops

# 输入区以 32 位字为单位。头部含长度、增量、当前圣水、可行动标志、手牌和两个事件。
# 最后四张合法落点表按字节排列，避免索引整套卡表。
HEADER = 20
CARDS = 124
CELLS = 576
INPUT_WORDS = HEADER + 2 * CARDS + CELLS + BOARD
MAX_HISTORY = 288


def incremental(policy, tokens, start, storage, ticks):
    """以两枚事件为上限，逐层缓存因果注意力的键和值。"""
    x = policy.emb[0](tokens[..., 0])
    for i in range(1, 6):
        x = x + policy.emb[i](tokens[..., i])
    for i, block in enumerate(policy.net[:-1]):
        y = attend(block.q(x), storage[i], start)
        x = x + block.o(y)
        x = x + block.ff(x)
    return policy.net[-1](x)


def draw(scores):
    # 独立指数变量的最小值采样，与分类分布同律。选择前后均使用完整的归一化分数。
    choice = (scores - torch.empty_like(scores).exponential_().log_()).argmax(1)
    logp = scores.gather(1, choice[:, None]).squeeze(1) - scores.logsumexp(1)
    return choice, logp


class LanePolicy:
    """图内不改权重。学习者在每组之间原位更新，交叉博弈的两份权重各用一套缓存。"""

    def __init__(self, width, model, heads):
        self.width = width
        self.model = model
        self.weights = dict(model.named_parameters())
        self.heads = dict(heads.named_parameters())
        self.tactics = getattr(heads, "tactics", None)
        device = next(model.parameters()).device
        self.storage = torch.zeros((5, 2, width, 3, MAX_HISTORY + 1, 64), device=device)
        self.ticks = torch.arange(MAX_HISTORY + 1, device=device)
        self.lane = torch.arange(width, device=device)
        # 只在天梯配对探索时原位写入，每局固定，独立验收恒为零。
        self.gate_shift = torch.zeros(width, device=device)
        self.public = None
        if getattr(self.tactics, "events", None) is not None:
            self.public = torch.zeros((width, 17), device=device, dtype=torch.long)

    def public_board(self, board, tokens, length, added):
        if self.public is None:
            return board
        # 等待时采样器会重算上一枚事件，按序号去重。同拍双出时两枚都按实际顺序处理。
        for i in range(2):
            event = tokens[:, i]
            fresh = ((i < added) & (length - added + i >= self.public[:, 0])
                     & (event[:, 1] == 1) & (event[:, 0] >= 2))
            newest = torch.cat((event[:, :1], self.public[:, 1:8], event[:, 3:4], self.public[:, 9:16]), 1)
            self.public[:, 1:].copy_(torch.where(fresh[:, None], newest, self.public[:, 1:]))
        self.public[:, 0].copy_(length)
        return torch.cat((board, self.public[:, 1:]), 1)

    def forward(self, x):
        # 没有新事件时重算末项，避免不同历史长度分支和主机同步。未使用的第二项始终被因果掩码隔离。
        width = self.width
        header = x[:, :HEADER].long()
        length, added = header[:, 0].clamp_min(1), header[:, 1].clamp_min(1)
        tokens = header[:, 8:].view(width, 2, 6)
        states = incremental(self.model, tokens, length - added, self.storage, self.ticks)
        h = states[self.lane, added - 1]
        ages = x[:, HEADER:HEADER + CARDS].long()
        cells = x[:, HEADER + CARDS:HEADER + 2 * CARDS] if self.model.placement is not None else None
        logits, h, u, previous = ops().memory_policy(h, ages, cells, self.weights)
        slots = header[:, 4:8]
        # 有效牌编号从 2 起。占位槽只在整行不可行动时提供有限归一化项，宿主跳过该行。
        available = (self.ticks[None, :CARDS, None] == slots[:, None, :]).any(2)
        available[:, 0] = header[:, 3] == 0
        logits = logits.masked_fill(~available, -torch.inf)
        # 局势策略的门与价值逐拍重算，不允许跨拍复用。
        gate = self.heads["gate.weight"]
        base = F.linear(h, gate[:, :-1], self.heads["gate.bias"]).squeeze(1)
        slope = gate[0, -1].expand(width)
        g = base + slope * (x[:, 2].float() / 100000.)
        value = F.linear(h, self.heads["value.weight"], self.heads["value.bias"]).squeeze(1)
        if self.tactics is not None:
            board = self.public_board(x[:, -BOARD:], tokens, length, added)
            logits, dg, dv, context = self.tactics(board, x[:, 2:3].float() / 100000., h, logits)
            g, value = g + dg + self.gate_shift, value + dv
        uniform = (header[:, 3] - 1).float() * (1. / 16777216.)
        play = (header[:, 3] != 0) & (uniform < torch.sigmoid(g))
        choice, conditional = draw(logits)
        card = choice * play
        logp = torch.where(play, F.logsigmoid(g) + conditional, F.logsigmoid(-g))
        which = (slots == card[:, None]).long().argmax(1)
        legal = x[:, HEADER + 2 * CARDS:-BOARD].contiguous().view(torch.bool).view(width, 4, CELLS)
        allowed = legal[self.lane, which] | (card[:, None] == 0)
        if self.tactics is None:
            grid = ops().placement(u, previous, card, allowed, self.weights)
        else:
            grid = self.tactics.grid(context, u, previous, card, allowed, self.weights)
        cell, cell_logp = draw(grid)
        picked = card != 0
        return torch.stack((card, cell * picked, value, logp + cell_logp * picked, base, slope), 1)


class BatchActor:
    """固定宽度的 CUDA 图，一次传输所有视角，一次回传全部动作。"""

    @torch.no_grad()
    def __init__(self, width, participants):
        if not 1 <= width <= 32 or len(participants) not in (1, 2):
            raise ValueError("批次宽度或参赛策略数量无效")
        self.width = width
        device = next(participants[0][0].parameters()).device
        self.host = torch.zeros((2 * width, INPUT_WORDS), dtype=torch.int32, pin_memory=True)
        self.device = torch.zeros_like(self.host, device=device)
        self.out = torch.empty((2 * width, 6), dtype=torch.float32, pin_memory=True)
        self.inputs, self.picks = self.host.numpy(), self.out.numpy()
        self.policies = [LanePolicy(2 * width // len(participants), *p) for p in participants]
        self.graph = torch.cuda.CUDAGraph()
        self.stream = torch.cuda.Stream(device=device)
        self.partner = torch.cuda.Stream(device=device) if len(participants) == 2 else None
        self.stream.wait_stream(torch.cuda.current_stream(device))
        # 预热不占用训练随机流。建图和恢复均从已保存的随机状态开始。
        with torch.random.fork_rng(devices=[device]), torch.cuda.stream(self.stream):
            self._forward()
            self.graph.capture_begin()
            try:
                self.device.copy_(self.host, non_blocking=True)
                self.result = self._forward()
                self.out.copy_(self.result, non_blocking=True)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(self.stream)

    def _forward(self):
        if self.partner is None:
            return self.policies[0].forward(self.device)
        # 两份权重和历史缓存互相独立。分支在输入复制后启动，仍按原顺序捕获随机操作。
        first, second = self.device.chunk(2)
        self.partner.wait_stream(self.stream)
        general = self.policies[0].forward(first)
        with torch.cuda.stream(self.partner):
            hog = self.policies[1].forward(second)
        self.stream.wait_stream(self.partner)
        return torch.cat((general, hog))

    def start(self):
        # 旧局的未来槽位受因果掩码隔离，清零同时防止旧局非有限值污染后续对战。
        self.host.zero_()
        for actor in self.policies:
            actor.storage.zero_()
            if actor.public is not None:
                actor.public.zero_()

    @torch.no_grad()
    def sample(self):
        self.graph.replay()
        torch.cuda.current_stream(self.device.device).synchronize()
        return self.picks
