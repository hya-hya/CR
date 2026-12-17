"""训练专用辅助监督。未来只用于构造标签，观测、递推、策略分布均保持因果。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from . import training_core
from .tensors import GATE_ACT, TimeMajorRecords

if TYPE_CHECKING:
    from .imitation import ILSequenceV4


HORIZONS = (4, 12, 24)


def future_labels(sequence: ILSequenceV4, horizons: Tensor) -> Tensor:
    """预测随后多个决策步内的首次出牌。0 代表完整地等过了窗口，-1 代表证据不足。"""
    if not isinstance(sequence.observations, TimeMajorRecords) or not isinstance(sequence.actions, TimeMajorRecords):
        raise TypeError("后续出牌监督需要扁平时间批次")
    trusted = sequence.valid_mask
    if sequence.gate_loss_mask is not None:
        trusted = trusted & sequence.gate_loss_mask
    t, n = trusted.shape
    a = sequence.actions.flat
    candidates = sequence.observations.flat.candidates
    if training_core.training_ops is not None:
        return training_core.training_ops.future_labels(
            trusted, sequence.episode_start, a.gate, a.candidate_uid, candidates.uid, candidates.mask,
            candidates.effective_card_vocab_id, horizons, GATE_ACT,
        )
    played = (a.gate == GATE_ACT).view(t, n)
    matches = (candidates.uid == a.candidate_uid[:, :1]) & candidates.mask
    chosen = (candidates.effective_card_vocab_id * matches).sum(1).view(t, n)
    chosen = chosen.masked_fill(matches.sum(1).view(t, n) != 1, -1)
    # 从尾部倒推下一个动作、断档或新局起点。末端无法断言后续一定等待。
    now = torch.arange(t, device=trusted.device)[:, None]
    stop = torch.where(played | ~trusted | sequence.episode_start, now, t)
    nearest = torch.cummin(stop.flip(0), dim=0).values.flip(0)
    after = torch.cat((nearest[1:], nearest.new_full((1, n), t)))
    card = torch.where(played & trusted & ~sequence.episode_start & (chosen > 0), chosen, -1)
    following = torch.cat((card, card.new_full((1, n), -1))).gather(0, after)
    labels = torch.where((after - now).unsqueeze(-1) > horizons, 0, following.unsqueeze(-1))
    return labels.masked_fill(~trusted.unsqueeze(-1), -1)


def anticipation_loss(logits: Tensor, labels: Tensor) -> Tensor:
    if training_core.training_ops is not None:
        return training_core.training_ops.anticipation_loss(logits, labels)
    loss = F.cross_entropy(
        logits.reshape(labels.numel(), -1).float(), labels.flatten(), ignore_index=-1, reduction="none"
    )
    weight = torch.where(labels.flatten() == 0, 0.25, 1.0) * (labels.flatten() != -1)
    return (weight * loss).sum() / weight.sum().clamp_min(1.0)
