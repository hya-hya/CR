"""按可信决策帧统计模仿学习指标，评估时统一使用未加权概率。"""

from __future__ import annotations

import torch
from torch import Tensor

from .imitation import ILSequenceV4, imitation_loss
from .learning import RecurrentEvaluationV4
from .tensors import GATE_ACT


_HEADS = (
    ("candidate", "candidate_count"),
    ("target", "target_count"),
    ("delay", "delay_count"),
    ("continue_action", "continue_count"),
    ("value", "value_count"),
)
VALIDATION_STAT_COUNT = 8 + 2 * len(_HEADS)


def validation_sums(sequence: ILSequenceV4, evaluation: RecurrentEvaluationV4) -> Tensor:
    valid = sequence.valid_mask if sequence.gate_loss_mask is None else sequence.gate_loss_mask
    expert_act = sequence.action_tensor("gate") == GATE_ACT
    act = expert_act & valid
    wait = ~expert_act & valid
    gate_log_prob = evaluation.components.gate_log_prob.float()
    act_probability = torch.where(expert_act, gate_log_prob.exp(), -gate_log_prob.expm1())
    losses = imitation_loss(
        sequence, evaluation, gate_act_weight=1.0, delay_neighbor_weight=0.0, trusted_actions_only=True,
    )
    # 固定形状归约，避免布尔索引在每个时间块触发多次设备同步。
    def masked_sum(values, mask):
        return values.masked_fill(~mask, 0).sum()

    totals = [
        act.sum(), wait.sum(),
        -masked_sum(gate_log_prob, act), -masked_sum(gate_log_prob, wait),
        -masked_sum(evaluation.log_prob.float(), valid), -masked_sum(evaluation.log_prob.float(), act),
        masked_sum(act_probability, valid), masked_sum((act_probability - expert_act.float()).square(), valid),
    ]
    for name, count_name in _HEADS:
        count = getattr(losses, count_name).float()
        totals.extend((getattr(losses, name).float() * count, count))
    return torch.stack([item.double() for item in totals])


def validation_metrics(stats: Tensor) -> dict[str, float | int | None]:
    if not bool(torch.isfinite(stats).all()):
        raise FloatingPointError("独立验证出现非有限损失")
    acts, waits, act_nll, wait_nll, joint, act_joint, predicted, brier, *heads = stats.tolist()
    count = acts + waits
    if not count:
        raise ValueError("验证集没有可信决策帧")
    result = {
        "gate_act_frames": int(acts),
        "gate_wait_frames": int(waits),
        "expert_act_rate": acts / count,
        "predicted_act_rate": predicted / count,
        "gate_nll": (act_nll + wait_nll) / count,
        "gate_act_nll": act_nll / acts if acts else None,
        "gate_wait_nll": wait_nll / waits if waits else None,
        "gate_brier": brier / count,
        "decision_nll": joint / count,
        "act_decision_nll": act_joint / acts if acts else None,
    }
    for (name, count_name), (total, n) in zip(_HEADS, zip(heads[::2], heads[1::2], strict=True), strict=True):
        result[name] = total / n if n else None
        result[count_name] = int(n)
    # 延迟只在真实出手时出现，按可信决策帧归一化。
    result["timing_nll"] = (
        (act_nll + wait_nll + result["delay"] * result["delay_count"]) / count
        if result["delay_count"] else None
    )
    return result
