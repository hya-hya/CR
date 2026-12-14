from types import SimpleNamespace

import pytest
import torch
from torch import nn

from native_runner.training.v4.gate_calibration import (
    GateCalibration,
    apply_to_gate_head,
    calibration_rows,
    compare_gate,
    select_gate,
)
from native_runner.training.v4.tensors import GATE_ACT


def test_calibration_rows_keep_forced_wait_and_trusted_mask():
    logits = torch.tensor([[-2.0, 1.0], [-torch.inf, -4.0]], dtype=torch.float64)
    labels = torch.tensor([[False, True], [False, True]])
    gate_log_prob = torch.where(labels, -torch.nn.functional.softplus(-logits),
                                -torch.nn.functional.softplus(logits))
    action_nll = labels * 2.0
    trusted = torch.tensor([[True, True], [True, False]])
    sequence = SimpleNamespace(
        actions=tuple(SimpleNamespace(gate=row.long() * GATE_ACT) for row in labels),
        valid_mask=torch.ones_like(trusted), gate_loss_mask=trusted,
    )
    evaluation = SimpleNamespace(
        components=SimpleNamespace(gate_log_prob=gate_log_prob), log_prob=gate_log_prob - action_nll,
    )

    rows, mask = calibration_rows(sequence, evaluation)

    torch.testing.assert_close(rows[:, :, 0], logits)
    torch.testing.assert_close(rows[:, :, 1], labels.double())
    torch.testing.assert_close(rows[:, :, 2], action_nll.double())
    torch.testing.assert_close(mask, trusted)


def test_replay_calibration_selects_affine_and_reduces_holdout_nll():
    expected = GateCalibration(0.6, -0.8)

    def replay(offset):
        logits = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64) + offset
        act_counts = (expected.apply(logits).sigmoid() * 200).round().long()
        labels = torch.arange(200)[None] < act_counts[:, None]
        regular = torch.stack((logits[:, None].expand_as(labels), labels.double(), labels * 2.0), dim=-1)
        forced_wait = torch.tensor([[-torch.inf, 0.0, 0.0]], dtype=logits.dtype).expand(100, -1)
        return torch.cat((regular.reshape(-1, 3), forced_wait))

    name, transform, metrics = select_gate({str(i): replay(i * 0.07) for i in range(10)})
    assert name == "affine"
    assert transform.scale == pytest.approx(expected.scale, abs=0.01)
    assert transform.bias == pytest.approx(expected.bias, abs=0.01)
    assert metrics["affine"]["decision_nll"] < metrics["bias"]["decision_nll"]
    blind = compare_gate({str(i): replay(-i * 0.08) for i in range(7)}, transform)
    assert blind["decision_nll_delta_ci95"][1] < 0.0
    assert blind["calibrated"]["predicted_act_rate"] == pytest.approx(
        blind["calibrated"]["expert_act_rate"], abs=0.003,
    )
    assert transform.apply(torch.tensor(-torch.inf)).sigmoid().item() == 0.0


def test_writing_calibration_changes_only_gate_log_odds():
    model = nn.Module()
    model.gate_head = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double()
    model.action_head = nn.Linear(3, 2)
    original = {name: param.detach().clone() for name, param in model.named_parameters()}
    inputs = torch.arange(12, dtype=torch.float64).reshape(4, 3) / 10.0
    previous = model.gate_head(inputs).diff(dim=-1)
    transform = GateCalibration(0.7, -0.35)
    apply_to_gate_head(model, transform)
    torch.testing.assert_close(model.gate_head(inputs).diff(dim=-1), transform.apply(previous))
    for name, param in model.named_parameters():
        if not name.startswith("gate_head.2."):
            torch.testing.assert_close(param, original[name], rtol=0, atol=0)
