"""对整局留出的专家样本拟合二元出牌门。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .imitation import ILSequenceV4
from .learning import RecurrentEvaluationV4
from .model import UniversalCardPolicyV4
from .tensors import GATE_ACT


@dataclass(frozen=True)
class GateCalibration:
    scale: float = 1.0
    bias: float = 0.0

    def apply(self, logits: Tensor) -> Tensor:
        return logits * self.scale + self.bias


def calibration_rows(sequence: ILSequenceV4, evaluation: RecurrentEvaluationV4) -> tuple[Tensor, Tensor]:
    """各行携带 ACT 相对 logit、真值和动作头的条件 NLL。"""
    trusted = sequence.valid_mask if sequence.gate_loss_mask is None else sequence.gate_loss_mask
    expert_act = torch.stack([item.gate for item in sequence.actions]) == GATE_ACT
    log_selected = evaluation.components.gate_log_prob.double()
    log_other = (-log_selected.expm1()).log()
    logits = torch.where(expert_act, log_selected - log_other, log_other - log_selected)
    rows = torch.stack((logits, expert_act.double(), log_selected - evaluation.log_prob.double()), dim=-1)
    return rows.cpu(), trusted.cpu()


def fit_gate(rows: Tensor, *, affine: bool) -> GateCalibration:
    allowed = rows[:, 0].isfinite()
    x, label = rows[allowed, :2].double().unbind(dim=1)
    if not len(label) or not bool(label.any()) or bool(label.all()):
        raise ValueError("校准样本的合法出牌窗需要同时包含 ACT 和 WAIT")
    params = torch.zeros(2 if affine else 1, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [params], max_iter=70, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        logits = x * params[1].exp() + params[0] if affine else x + params[0]
        loss = F.binary_cross_entropy_with_logits(logits, label)
        loss.backward()
        return loss

    optimizer.step(closure)
    trained = params.detach()
    scale = float(trained[1].exp()) if affine else 1.0
    bias = float(trained[0])
    if not bool(torch.isfinite(trained).all()) or not 0.0 < scale < float("inf"):
        raise FloatingPointError("出牌门校准系数非有限")
    return GateCalibration(scale=scale, bias=bias)


def _sums(rows: Tensor, calibration: GateCalibration) -> Tensor:
    raw, label, conditional_nll = rows.unbind(dim=1)
    logits = calibration.apply(raw)
    probability = logits.sigmoid()
    # 由合法性强制 WAIT 时相对 logit 为 -inf，正确 WAIT 的损失为 0。
    gate_nll = torch.where(label.bool(), F.softplus(-logits), F.softplus(logits))
    nll = gate_nll + conditional_nll
    return torch.stack((
        rows.new_tensor(rows.shape[0]), label.sum(), probability.sum(), gate_nll.sum(),
        (probability - label).square().sum(), nll.sum(), nll[label.bool()].sum(),
    ))


def _metrics(sums: Tensor) -> dict[str, float | int | None]:
    count, acts, predicted, gate, brier, joint, act_joint = sums.tolist()
    if not count or not bool(torch.isfinite(sums).all()):
        raise ValueError("校准统计缺少可信帧或存在非有限值")
    return {
        "frames": int(count), "act_frames": int(acts),
        "expert_act_rate": acts / count, "predicted_act_rate": predicted / count,
        "gate_nll": gate / count, "gate_brier": brier / count, "decision_nll": joint / count,
        "act_decision_nll": act_joint / acts if acts else None,
    }


def select_gate(replays: Mapping[str, Tensor], *, folds: int = 5) -> tuple[str, GateCalibration, dict]:
    """在完整对局上做交叉验证，最后用整个校准集拟合胜出的变换。"""
    tags = sorted(replays, key=lambda tag: hashlib.sha256(tag.encode()).digest())
    if not 2 <= folds <= len(tags):
        raise ValueError("校准对局数应至少等于交叉验证折数")
    metrics = {}
    options = ("identity", "bias", "affine")
    totals = {name: torch.zeros(7, dtype=torch.float64) for name in options}
    for fold in range(folds):
        fit = torch.cat([replays[tag] for index, tag in enumerate(tags) if index % folds != fold])
        holdout = torch.cat([replays[tag] for tag in tags[fold::folds]])
        for name in options:
            transform = GateCalibration() if name == "identity" else fit_gate(fit, affine=name == "affine")
            totals[name] += _sums(holdout, transform)
    for name in options:
        metrics[name] = _metrics(totals[name])
    selected = min(options, key=lambda name: float(metrics[name]["decision_nll"]))
    transform = GateCalibration() if selected == "identity" else fit_gate(
        torch.cat(list(replays.values())), affine=selected == "affine",
    )
    return selected, transform, metrics


def compare_gate(
    replays: Mapping[str, Tensor], calibration: GateCalibration, *, bootstrap_draws: int = 2000,
) -> dict:
    baseline = torch.stack([_sums(rows, GateCalibration()) for rows in replays.values()])
    adjusted = torch.stack([_sums(rows, calibration) for rows in replays.values()])
    # 重采样单位是完整回放，避免把一局中的相邻帧视为独立样本。
    rng = torch.Generator().manual_seed(71)
    samples = torch.randint(len(replays), (bootstrap_draws, len(replays)), generator=rng)
    differences = ((adjusted[:, 5] - baseline[:, 5])[samples].sum(dim=1) / baseline[:, 0][samples].sum(dim=1))
    interval = torch.quantile(differences, torch.tensor([0.025, 0.975], dtype=differences.dtype))
    return {
        "replays": len(replays), "baseline": _metrics(baseline.sum(dim=0)),
        "calibrated": _metrics(adjusted.sum(dim=0)),
        "decision_nll_delta_ci95": interval.tolist(),
    }


@torch.no_grad()
def apply_to_gate_head(model: UniversalCardPolicyV4, calibration: GateCalibration) -> None:
    layer = model.gate_head[-1]
    if not isinstance(layer, nn.Linear) or layer.bias is None or layer.out_features != 2:
        raise TypeError("出牌门必须以带偏置的二元线性层结尾")
    layer.weight.mul_(calibration.scale)
    layer.bias.mul_(calibration.scale)
    layer.bias[GATE_ACT].add_(calibration.bias)
