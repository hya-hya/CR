import pytest
import torch

from native_runner.training.replay252k.train import mobile_schedule, update_ema


def test_ema_uses_input_parameters_without_updating_them():
    a, b = (torch.nn.Linear(2, 1, bias=False) for _ in range(2))
    with torch.no_grad():
        a.weight.fill_(2)
        b.weight.fill_(6)
    update_ema(a, b, .75)
    torch.testing.assert_close(a.weight, torch.full_like(a.weight, 3))
    torch.testing.assert_close(b.weight, torch.full_like(b.weight, 6))
    update_ema(a, b, 0.)
    torch.testing.assert_close(a.weight, b.weight)


def test_curriculum_matches_endpoints_and_matched_mean():
    vals = [mobile_schedule(.35,.85,i/3) for i in range(4)]
    assert vals[0] == .35 and vals[-1] == .85
    assert sum(vals)/len(vals) == pytest.approx(.6)
    assert mobile_schedule(.6,.6,.5) == .6
