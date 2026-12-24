"""固定批次的单精度蒸馏更新。保留每轮乱序、尾批、无出牌批与独立的技能损失。"""
import torch
from torch.nn import functional as F


def forward(heads, x, plays=None):
    board, mana, hidden, prior, allowed, card, cell, mask, grid, xform = x
    mana = mana[:, None]
    scores, gate, val, z = heads.tactics(board, mana, hidden, prior.masked_fill(~allowed, -torch.inf))
    gate = gate + heads.gate(torch.cat((hidden, mana), 1)).squeeze(1)
    joint, _, fctx, hand = heads.forms(board, xform, z, gate, scores, val)
    if plays is None:
        plays = (card > 1).nonzero().flatten()
    if not plays.numel():
        return joint, grid[:0]
    picked = card[plays]
    tiles = (grid[plays] + heads.tactics.spatial(picked) + heads.tactics.place(
        torch.cat((z[plays], heads.tactics.card(picked)), 1))
        + heads.forms.grid(fctx[plays], hand[plays], board[plays], picked))
    return joint, tiles.masked_fill(~mask[plays], -torch.inf)


def objective(heads, x, slots):
    # 补位复用第一条合法出牌的输入以保持有限的归一化分母，目标用 -1 排除。
    # 整批没有出牌时完全跳过落点分支，AdamW 不更新其动量和权重衰减。
    valid = slots >= 0
    plays = torch.where(valid, slots, slots[:1])
    joint, tiles = forward(heads, x, plays)
    labels = x[5]
    ce = F.cross_entropy(joint, labels, reduction="none")

    def mean_if(mask):
        return ce.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)

    loss = ce.mean() + .08 * mean_if(labels > 0) + .10 * mean_if(labels == 1)
    if plays.numel():
        cells = x[6][plays].masked_fill(~valid, -1)
        loss = loss + .25 * F.cross_entropy(tiles, cells, ignore_index=-1)
    return loss


def minibatches(labels):
    """一次生成整轮索引和出牌位置，避免每步从显卡读回条件。"""
    order = torch.randperm(len(labels), device=labels.device)
    full = (len(order) // 256) * 256
    if full:
        ids = order[:full].view(-1, 256)
        plays = labels[ids] > 1
        counts = plays.sum(1).tolist()
        positions = torch.arange(256, device=order.device).expand_as(ids)
        slots = positions.masked_fill(~plays, 256).sort(1).values
        slots.masked_fill_(slots == 256, -1)
        for idx, row, count in zip(ids.unbind(), slots.unbind(), counts, strict=True):
            # 超过常见宽度时保留全部真实落点，绝不截断。
            yield idx, row[:0 if count == 0 else 32 if count <= 32 else 256]
    if full < len(order):
        tail = order[full:]
        yield tail, (labels[tail] > 1).nonzero().flatten()


class Updates:
    def __init__(self, heads, train):
        self.heads = heads
        self.train = train
        self.optimizer = torch.optim.AdamW((
            {"params": heads.forms.parameters(), "lr": 6e-4},
            {"params": heads.tactics.parameters(), "lr": 1e-4},
            {"params": heads.gate.parameters(), "lr": 4e-4},
        ), weight_decay=.01, capturable=True, fused=True)
        self.graphs = {}
        self.warm = {}
        self.steps = 0

    def _step(self, idx, slots):
        self.optimizer.zero_grad(set_to_none=True)
        loss = objective(self.heads, [v.index_select(0, idx) for v in self.train], slots)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.heads.parameters(), 2.)
        torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "蒸馏损失或梯度非有限")
        self.optimizer.step()

    def step(self, idx, slots):
        width = slots.numel()
        # 预热直接计入真实更新。捕获只记录算子，新图也要重放一次。
        if len(idx) != 256 or self.warm.get(width, 0) < 3:
            self._step(idx, slots)
            if len(idx) == 256:
                self.warm[width] = self.warm.get(width, 0) + 1
        else:
            if width not in self.graphs:
                graph = torch.cuda.CUDAGraph()
                indices = idx.clone()
                positions = slots.clone()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    self._step(indices, positions)
                self.graphs[width] = graph, indices, positions
            graph, indices, positions = self.graphs[width]
            indices.copy_(idx)
            positions.copy_(slots)
            graph.replay()
        self.steps += 1

    def epoch(self):
        for idx, slots in minibatches(self.train[5]):
            self.step(idx, slots)
        # 完成整轮更新并检查异步错误后，才允许参与验证选轮。
        torch.cuda.current_stream().synchronize()
