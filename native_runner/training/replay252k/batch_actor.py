"""FL16 同策略批量决策。每个视角只追加已核实的公开事件，缓存仅在一组对局内有效。"""

import numpy as np
import torch
from torch.nn import functional as F
from .batch_attention import attend
from .tactics import BOARD
from .skills import EXTRA
from .volume import ARENA_GAMES

from .training_core import ops

# 输入区以 32 位字为单位。头部含长度、增量、当前圣水、可行动标志、手牌和两个事件。
# 最后四张合法落点表按字节排列，避免索引整套卡表。
HEADER = 20
CARDS = 124
CELLS = 576
INPUT_WORDS = HEADER + CELLS + BOARD
MAX_HISTORY = 288
# 双事件编码一次处理 512 个视角，集中出牌超出时整宽重算。
HISTORY_ROWS = 512


def incremental(policy, tokens, start, storage, ticks, lanes=None):
    """以两枚事件为上限，逐层缓存因果注意力的键和值。"""
    x = policy.emb[0](tokens[..., 0])
    for i in range(1, 6):
        x = x + policy.emb[i](tokens[..., i])
    for i, block in enumerate(policy.net[:-1]):
        y = attend(block.q(x), storage[i], start, lanes)
        x = x + block.o(y)
        x = x + block.ff(x)
    return policy.net[-1](x)


def gate_uniform(scores):
    # 保持原门控分布的 24 位离散区间，随机状态随 CUDA 断点恢复。
    return torch.randint(1 << 24, scores.shape, device=scores.device, dtype=torch.int32).float() * (2. ** -24)


def draw(scores):
    # 独立指数变量的最小值采样，与分类分布同律。选择前后均使用完整的归一化分数。
    choice = (scores - torch.empty_like(scores).exponential_().log_()).argmax(1)
    logp = scores.gather(1, choice[:, None]).squeeze(1) - scores.logsumexp(1)
    return choice, logp


class LanePolicy:
    """图内不改权重。学习者在每组之间原位更新，交叉博弈的两份权重各用一套缓存。"""

    def __init__(self, width, model, heads, *, cache_history=False):
        self.width = width
        self.forms = getattr(heads, "forms", None)
        self.model = model
        self.weights = dict(model.named_parameters())
        self.heads = dict(heads.named_parameters())
        self.tactics = getattr(heads, "tactics", None)
        device = next(model.parameters()).device
        self.storage = torch.zeros((5, 2, width, 3, MAX_HISTORY + 1, 64), device=device)
        self.ticks = torch.arange(MAX_HISTORY + 1, device=device)
        self.lane = torch.arange(width, device=device)
        self.hidden = torch.zeros((width, 192), device=device) if cache_history else None
        self.indices = None
        self.seen = torch.zeros(width, dtype=torch.long, device=device)
        self.ages = torch.zeros((width, CARDS), dtype=torch.long, device=device)
        self.cells = torch.zeros((width, CARDS), dtype=torch.int32, device=device) if model.placement is not None else None
        # 按对局缓存可见的对手事件，不能带入下一局。
        self.public = None
        if getattr(self.tactics, "events", None) is not None:
            self.public = torch.zeros((width, 17), device=device, dtype=torch.long)

    def rotation(self, tokens, length, added):
        # 等待拍重送最后一枚事件，以历史长度去重。双出时按原生顺序更新。
        for i in range(2):
            event = tokens[:, i]
            own = ((i < added) & (length - added + i >= self.seen)
                   & (event[:, 1] == 2) & (event[:, 0] >= 2))
            match = own[:, None] & (self.ticks[None, :CARDS] == event[:, :1])
            advance = own[:, None] & (self.ages > 0) & (self.ages < 16)
            self.ages.copy_(torch.where(match, 1, self.ages + advance))
            if self.cells is not None:
                self.cells.copy_(torch.where(match, event[:, 2:3].int(), self.cells))
        self.seen.copy_(torch.maximum(self.seen, length))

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
        # 未使用的第二项始终被因果掩码隔离。
        width = self.width
        header = x[:, :HEADER].long()
        length, added = header[:, 0].clamp_min(1), header[:, 1].clamp_min(1)
        tokens = header[:, 8:].view(width, 2, 6)
        # 仅复用无新事件视角的历史隐层。轮转、战场、技能、采样和价值仍按完整宽度执行。
        indices = self.indices
        if indices is None:
            states = incremental(self.model, tokens, length - added, self.storage, self.ticks)
            h = states[self.lane, added - 1]
            if self.hidden is not None:
                self.hidden.copy_(h)
        else:
            states = incremental(self.model, tokens[indices], (length - added)[indices],
                                 self.storage, self.ticks, indices)
            self.hidden.index_copy_(0, indices, states[self.lane[:len(indices)], added[indices] - 1])
            h = self.hidden
        self.rotation(tokens, length, added)
        logits, h, u, previous = ops().memory_policy(h, self.ages, self.cells, self.weights)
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
            board = self.public_board(x[:, INPUT_WORDS-BOARD:INPUT_WORDS], tokens, length, added)
            logits, dg, dv, context = self.tactics(board, x[:, 2:3].float() / 100000., h, logits)
            g, value = g + dg, value + dv
        if self.forms is not None:
            joint, value, z, hand = self.forms(board, x[:, INPUT_WORDS:], context, g, logits, value)
            card, logp = draw(joint)
        else:
            uniform = gate_uniform(g)
            play = (header[:, 3] != 0) & (uniform < torch.sigmoid(g))
            choice, conditional = draw(logits)
            card = choice * play
            logp = torch.where(play, F.logsigmoid(g) + conditional, F.logsigmoid(-g))
        which = (slots == card[:, None]).long().argmax(1)
        legal = x[:, HEADER:INPUT_WORDS-BOARD].contiguous().view(torch.bool).view(width, 4, CELLS)
        allowed = legal[self.lane, which] | (card[:, None] < 2)
        if self.tactics is None:
            grid = ops().placement(u, previous, card, allowed, self.weights)
        else:
            grid = self.tactics.grid(context, u, previous, card, allowed, self.weights)
        if self.forms is not None:
            grid = grid + self.forms.grid(z, hand, board, card)
        cell, cell_logp = draw(grid)
        picked = card >= 2
        return torch.stack((card, cell * picked, value, logp + cell_logp * picked, base, slope), 1)


class BatchActor:
    """固定宽度的 CUDA 图，一次传输所有视角，一次回传全部动作。"""

    @torch.no_grad()
    def __init__(self, width, participants):
        if not 1 <= width <= ARENA_GAMES or len(participants) not in (1, 2):
            raise ValueError("批次宽度或参赛策略数量无效")
        self.width = width
        device = next(participants[0][0].parameters()).device
        self.skills = hasattr(participants[0][1], "forms")
        if any(hasattr(h, "forms") != self.skills for _, h in participants):
            raise ValueError("参赛策略动作空间不同")
        if device.type != "cuda":
            raise ValueError("批量策略需要 CUDA")
        self.device = torch.zeros((2 * width, INPUT_WORDS + (EXTRA if self.skills else 0)),
                                  dtype=torch.int32, device=device)
        self.out = torch.empty((2 * width, 6), dtype=torch.float32, pin_memory=True)
        self.picks = self.out.numpy()
        cache_history = self.skills
        self.policies = [LanePolicy(2 * width // len(participants), *p, cache_history=cache_history)
                         for p in participants]
        self.partial = None
        self.small_history = {}
        self.last_header = None
        if cache_history:
            if width != ARENA_GAMES:
                raise ValueError("增量历史复用只用于满宽技能训练")
            self.last_header = np.zeros((2 * width, 2), np.int32)
            self.index_host = torch.empty((len(participants), HISTORY_ROWS),
                                          dtype=torch.long, pin_memory=True)
            self.index_device = torch.empty_like(self.index_host, device=device)
            self.index_array = self.index_host.numpy()
            self.index_array[:] = np.arange(HISTORY_ROWS)
        self.stream = torch.cuda.Stream(device=device)
        self.partner = torch.cuda.Stream(device=device) if len(participants) == 2 else None
        self.stream.wait_stream(torch.cuda.current_stream(device))
        # 预热不占用训练随机流。建图和恢复均从已保存的随机状态开始。
        with torch.random.fork_rng(devices=[device]), torch.cuda.stream(self.stream):
            # 每次只回放一张图。即使新增事件集中在同一窗口，也能用整宽图完整处理。
            self.graph = self._capture(False)
            if cache_history:
                self.partial = self._capture(HISTORY_ROWS)
                self.small_history = {n: self._capture(n) for n in (128, 256)}
        torch.cuda.current_stream(device).wait_stream(self.stream)

    def _capture(self, partial):
        graph = torch.cuda.CUDAGraph()
        if partial:
            self.index_device.copy_(self.index_host, non_blocking=True)
            for policy, indices in zip(self.policies, self.index_device, strict=True):
                policy.indices = indices[:partial]
        self._forward()
        graph.capture_begin()
        try:
            if partial:
                self.index_device.copy_(self.index_host, non_blocking=True)
            self.out.copy_(self._forward(), non_blocking=True)
        finally:
            graph.capture_end()
            for policy in self.policies:
                policy.indices = None
        return graph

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
        self.device.zero_()
        if self.last_header is not None:
            self.last_header.fill(-1)
        for actor in self.policies:
            actor.storage.zero_()
            actor.seen.zero_()
            actor.ages.zero_()
            if actor.cells is not None:
                actor.cells.zero_()
            if actor.hidden is not None:
                actor.hidden.zero_()
            if actor.public is not None:
                actor.public.zero_()

    @torch.no_grad()
    def sample(self, field):
        if field.inputs is not self.device:
            raise ValueError("策略与局面必须共享同一 CUDA 输入")
        graph = self.graph
        if self.last_header is not None:
            # 同一局只追加已核实的事件。双事件转单事件时也重算，以保持浮点归约次序。
            current = field.headers
            changed = ((current[:, 0] != self.last_header[:, 0]) |
                       (current[:, 1] != self.last_header[:, 1]))
            self.last_header[:] = current
            groups = changed.reshape(len(self.policies), -1)
            maximum = groups.sum(1).max()
            if maximum <= HISTORY_ROWS:
                graph = self.partial
                rows = HISTORY_ROWS
                for n, candidate in getattr(self, "small_history", {}).items():
                    if maximum <= n:
                        rows, graph = n, candidate
                        break
                for mask, dst in zip(groups, self.index_array, strict=True):
                    # 填充也取不同的真实视角，防止多个程序同时写同一份键值缓存。
                    ids = np.flatnonzero(mask)
                    dst[:len(ids)] = ids
                    dst[len(ids):rows] = np.flatnonzero(~mask)[:rows - len(ids)]
        graph.replay()
        torch.cuda.current_stream(self.device.device).synchronize()
        return self.picks
