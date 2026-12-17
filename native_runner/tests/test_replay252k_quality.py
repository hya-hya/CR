"""单轮训练、冻结父策略和同局验证的回归检查。"""

from copy import deepcopy
import sys

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import quality, train


@pytest.mark.parametrize("args, expected", [([], 1), (["--epochs", "3"], 3),
                                            (["--post-train", "--refine-from", "parent"], 1)])
def test_default_rounds(args, expected):
    assert train.argument_parser().parse_args(args).epochs == expected


@pytest.mark.parametrize("args", [[], ["--refine-from", "p", "--hog26-only"],
                                  ["--refine-from", "p", "--evaluate-only"],
                                  ["--refine-from", "p", "--fresh-holdout", "1"]])
def test_post_requires_full_parent_training(monkeypatch, args, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--post-train", *args])
    with pytest.raises(SystemExit):
        train.main()
    assert "--post-train 需要" in capsys.readouterr().err


@pytest.mark.parametrize("steps,warmup", [(1, 1), (2, 1), (797, 80), (9600, 180)])
def test_peak_is_reached_before_decay(steps, warmup):
    rates = np.array([quality.lr_factor(i + 1, steps) for i in range(steps)])
    assert rates.max() == 1 and rates.argmax() == warmup - 1
    assert (np.diff(rates[:warmup]) > 0).all() and (np.diff(rates[warmup - 1:]) < 0).all()
    if steps > 1:
        assert rates[-1] == .08
    with pytest.raises(ValueError):
        quality.lr_factor(0, steps)


def test_paired_evidence_and_tampering(tmp_path):
    (tmp_path / "dev.txt").write_text("a\nb\nc\n")
    scenarios = train.MOBILE_SCENARIOS
    first = np.tile([4, 1, 1, 1, 1], (3, 1))
    last = np.tile([4, 2, 2, 2, 2], (3, 1))
    before = {k: dict(plays=12, joint=.25) for k in scenarios}
    after = {k: dict(plays=12, joint=.5) for k in scenarios}
    recipe = dict(lr_schedule=quality.SCHEDULE, post_train=quality.POST)
    state = dict(**recipe, parent_sha256="a" * 64)
    info = dict(parent_sha256=state["parent_sha256"], parent_dev=before,
                anchor=quality.anchor_report(torch.tensor([7., .01, .02])))
    row = dict(epoch=1, dev=after, post_training=info, train_recipe=recipe)
    quality.evidence(tmp_path, row, first, last, scenarios)
    quality.verify(tmp_path, row, state, scenarios)
    quality.evidence(tmp_path, row, first, last, scenarios)
    with pytest.raises(ValueError, match="恢复"):
        quality.evidence(tmp_path, dict(row, dev=before, post_training=deepcopy(info)), first, first, scenarios)
    assert info["comparison"]["paired_95"] == [.25, .25]
    assert info["comparison"]["verdict"] == "improved"
    assert quality.comparison(after, before, scenarios, last, first)["verdict"] == "regressed"
    assert quality.comparison(after, after, scenarios, last, last)["verdict"] == "inconclusive"
    for key, value in (("parent_sha256", "x"), ("anchor", {}), ("comparison", {})):
        bad = deepcopy(row)
        bad["post_training"][key] = value
        with pytest.raises(ValueError):
            quality.verify(tmp_path, bad, state, scenarios)
    (tmp_path / "dev.txt").write_text("b\na\nc\n")
    with pytest.raises(ValueError, match="证据"):
        quality.verify(tmp_path, row, state, scenarios)
    (tmp_path / "dev.txt").write_text("a\nb\nc\n")
    (tmp_path / "post-1.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="证据"):
        quality.verify(tmp_path, row, state, scenarios)


def test_dev_order_and_missing_scenarios():
    z = np.array([[2, 2, 4, 1], [3, 1, 8, 2], [2, 2, 1, 3], [3, 2, 5, 4]])
    n = np.array([3, 1])
    tables = [train.pack(z, n, mode, "cpu") for mode in (False, True)]
    counts = np.zeros((2, 5), dtype=np.int64)
    per_game = np.zeros((2, 4), dtype=np.int64)
    model = train.Policy(placement_memory=True)
    metrics = train.evaluate_scenarios(model, tables, np.array([1, 0]), n, opponent=None, spell_table=None,
                                       scenarios=train.MOBILE_SCENARIOS, per_game=per_game, joint_counts=counts)
    assert counts[:, 0].tolist() == [1, 2]
    assert per_game[::-1, 3].tolist() == counts[:, 1].tolist()
    quality.comparison(metrics, metrics, train.MOBILE_SCENARIOS, counts, counts)


@pytest.mark.parametrize("stats", [[0., 0., 0.], [2., float("nan"), 0.], [2., -1., .1]])
def test_missing_anchor_rejected(stats):
    with pytest.raises(ValueError):
        quality.anchor_report(torch.tensor(stats))


def test_initial_placement_memory_does_not_shift_other_initialization():
    torch.manual_seed(71)
    baseline = train.fresh_policy(placement_memory=False)
    expected = torch.get_rng_state()
    torch.manual_seed(71)
    candidate = train.fresh_policy(placement_memory=True)
    assert torch.equal(torch.get_rng_state(), expected)
    assert baseline.placement is None and candidate.placement is not None
    for name, param in baseline.named_parameters():
        torch.testing.assert_close(candidate.get_parameter(name), param, rtol=0, atol=0)
    history = torch.tensor([[[0, 0, 0, 0, 0, 0], [2, 2, 118, 1, 1, 1]]])
    side = torch.full((1, 2), 2)
    torch.testing.assert_close(baseline.predict(history, side, side), candidate.predict(history, side, side))



def test_scratch_temporal_schedule_keeps_learning_after_trunk_decay():
    rates = np.array([quality.lr_factor(i + 1, 797, scratch_temporal=True) for i in range(797)])
    assert rates.argmax() == 179 and rates[179] == 1
    assert (np.diff(rates[:180]) > 0).all() and (np.diff(rates[179:]) < 0).all()
    assert rates[-1] == .30
