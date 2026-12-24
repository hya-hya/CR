"""从公开出牌记录生成记牌和预判的标签与评估指标。"""
import numpy as np
import torch


def labels(info):
    """只把对手实际执行的普通牌用作标签，未观察完整时距的末段按删失处理。"""
    result = np.full((len(info), 7), -1, np.int64)
    edges = np.searchsorted(info[:, 0], np.arange(info[-1, 0] + 2))
    for lane in range(len(edges) - 1):
        section = slice(edges[lane], edges[lane + 1])
        now = info[section, 9]
        other = lane ^ 1
        events = info[edges[other]:edges[other + 1]]
        plays = events[events[:, 7] > 0]
        if not len(plays) or not len(now):
            raise ValueError("原生对局缺少双侧实际出牌")
        ticks = plays[:, 9] + 1
        count = np.searchsorted(ticks, now, side="right")
        prev = count[:, None] - np.arange(1, 5)
        result[section, :4] = np.where(prev >= 0, plays[prev.clip(0), 7], -1)
        for k, horizon in enumerate((20, 60, 120), 4):
            nxt = count.clip(max=len(plays) - 1)
            last = np.maximum(now[-1], events[-1, 9])
            result[section, k] = np.where((count < len(plays)) & (ticks[nxt] <= now + horizon),
                                          plays[nxt, 7], np.where(now + horizon <= last, 0, -1))
    return result


@torch.no_grad()
def evaluate_scout(head, tensors):
    hidden, board, mana, targets = tensors
    pred = torch.cat([head.context(b, e, h)[1].argmax(-1) for h,b,e in
                      zip(hidden.split(4096), board.split(4096), mana.split(4096), strict=True)])
    valid = targets >= 0
    match = pred == targets
    def ratio(mask):
        return dict(samples=int(mask.sum()), correct=int((mask & match).sum()))
    result = {}
    for name, j in zip(("recent1", "recent2", "recent3", "recent4", "1s", "3s", "6s"), range(7), strict=True):
        mask = torch.zeros_like(valid)
        mask[:, j] = valid[:, j]
        result[name] = ratio(mask)
        if j >= 4:
            result[name]["actual_play"] = ratio(mask & (targets >= 2))
    return result
