import numpy as np
import pytest
import torch

from native_runner.training.replay252k.model import cycle_indices
from native_runner.training.replay252k.train import (
    corrupt_mobile_history, evaluate, inputs, mask_own_cells, pack,
)


def test_missing_preserves_targets_and_resets_previous_location():
    z = np.array([[2, 2, 576, 1], [3, 1, 18, 5], [2, 2, 90, 7], [4, 2, 11, 10]])
    batch = pack(z, np.array([4]), True, "cpu")
    original = batch.clone()
    history = inputs(batch, True)
    masked = mask_own_cells(history, torch.tensor([[0, 0, 0, 1, 0]]), torch.Generator())
    assert masked[0, :, 2].tolist() == [0, 576, 0, 0, 11]
    assert history[0, 3, 2] == 90
    assert torch.equal(batch, original)
    side = torch.full_like(history[..., 1], 2)
    ages, cells = cycle_indices(masked, side, with_cells=True)
    assert torch.equal(ages, cycle_indices(history, side))
    assert cells[0, :, 2].tolist() == [0, 576, 576, 0, 0]


def test_masking_reproducible_and_does_not_touch_skills_or_other_fields():
    x = torch.tensor([[[1, 2, 4, 1, 1, 1], [2, 2, 42, 2, 3, 2], [3, 1, 0, 3, 5, 3]]]).repeat(256, 1, 1)
    def draw(fraction):
        return corrupt_mobile_history(x, fraction, torch.Generator().manual_seed(71))
    a = draw(0.5)
    assert torch.equal(a, draw(0.5))
    assert torch.equal(x, draw(0))
    assert 0 < (a[:, 1, 2] == 0).sum() < len(x)
    a[:, 1, 2] = 42
    assert torch.equal(a, x)


@pytest.mark.parametrize("rate", [-0.01, 1.01, float("nan")])
def test_invalid_missing_rate(rate):
    with pytest.raises(ValueError, match="缺失率"):
        evaluate(torch.nn.Identity(), [], [], [], missing_rate=rate)


def test_stress_evaluation_preserves_scoring_and_uses_identical_masks():
    from native_runner.training.replay252k.model import Policy

    z = np.array([[2, 2, 123, 10], [3, 1, 456, 20], [2, 2, 89, 30]])
    n = np.array([len(z)])
    tables = [pack(z, n, mode, "cpu") for mode in (False, True)]
    model = Policy(placement_memory=True)
    histories = []
    model.emb[2].register_forward_pre_hook(lambda _, args: histories.append(args[0].clone()))
    for rate in (0, 0.5, 0.5, 1):
        metrics = evaluate(model, tables, np.array([0]), n, missing_rate=rate)
        assert metrics["mobile"]["plays"] == 2
        assert metrics["mobile"]["repeat"]["plays"] == 1
    assert all(torch.equal(x, histories[0]) for x in histories[::2])
    assert torch.equal(histories[3], histories[5])
    assert histories[1][0].tolist() == [0, 123, 0, 89]
    assert not histories[-1].any()


def test_regular_mask_schedule_keeps_positive_floor():
    from native_runner.training.replay252k.train import DEFAULT_MASKED_GAMES, mask_schedule

    rates = [mask_schedule(DEFAULT_MASKED_GAMES, step / 100) for step in range(101)]
    assert all(a > b > 0 for a, b in zip(rates, rates[1:]))
    assert rates[0] == pytest.approx(DEFAULT_MASKED_GAMES)
    assert rates[-1] == pytest.approx(DEFAULT_MASKED_GAMES / 6)
    for bad in (0, -1, float("nan"), 1.01):
        with pytest.raises(ValueError):
            mask_schedule(bad, 0.5)


def test_only_masks_before_own_supervision_count():
    from native_runner.training.replay252k.train import masked_counts

    z = np.array([[2, 2, 576, 1], [3, 1, 18, 5], [2, 2, 90, 7], [4, 1, 11, 10]])
    batch = pack(z, np.array([4]), True, "cpu")
    x = inputs(batch, True)
    masked = mask_own_cells(x, 1, torch.Generator())
    assert masked_counts(x, masked, batch[:, 1:]).tolist() == [1, 1, 1]
    masked[:, 1] = x[:, 1]
    assert masked_counts(x, masked, batch[:, 1:]).tolist() == [1, 0, 0]


@pytest.mark.parametrize("flag", ["--masked-games", "--mobile-fraction", "--mobile-fraction-end"])
def test_training_cannot_bypass_masking(monkeypatch, flag, capsys):
    from native_runner.training.replay252k.train import main

    monkeypatch.setattr("sys.argv", ["train", "--data", "unused", "--out", "unused", flag, "0"])
    with pytest.raises(SystemExit):
        main()
    assert "常规训练" in capsys.readouterr().err


def test_regular_mask_record_rejects_empty_or_invalid_evidence():
    from native_runner.training.replay252k.train import MASK_VERSION, validate_mask_record

    record = dict(epoch=1, train_recipe=dict(mask_version=MASK_VERSION, masked_games=0.3),
                  train_mask=dict(eligible=10, hidden=3, games=2, validation_rate=0.5),
                  train_history_mix=dict(mobile_games=4),
                  dev=dict(mobile=dict(plays=10), mobile_missing=dict(plays=10, card_nll=1, cell_nll=2, joint=0.1)))
    validate_mask_record(record)
    for key, value in (("games", 0), ("hidden", 0), ("hidden", 10), ("validation_rate", 0)):
        with pytest.raises(ValueError, match="遮蔽"):
            validate_mask_record(dict(record, train_mask={**record["train_mask"], key: value}))
    record["dev"]["mobile_missing"]["joint"] = float("nan")
    with pytest.raises(ValueError, match="遮蔽"):
        validate_mask_record(record)


def test_training_checks_opponent_tasks_in_missing_validation():
    from native_runner.training.replay252k.opponent import report
    from native_runner.training.replay252k.train import validate_opponent_record

    record = dict(epoch=1, train_mask={}, train_opponent=report(torch.ones(2, 3)),
                  dev={name: dict(opponent=report(torch.ones(2, 3)))
                       for name in ("complete", "mobile", "mobile_missing")})
    validate_opponent_record(record)
    record["dev"]["mobile_missing"]["opponent"]["forecast"]["labels"] = 0
    with pytest.raises(ValueError, match="forecast"):
        validate_opponent_record(record)


def test_scenario_history_balances_games_and_preserves_labels():
    from native_runner.training.replay252k.train import scenario_history

    history = torch.tensor([2, 2, 43, 5, 3, 1]).repeat(41, 1024, 1)
    history[:, 0, 1] = 1
    original = history.clone()
    masked = scenario_history(history, torch.Generator().manual_seed(71))
    assert torch.equal(original, history)
    assert torch.equal(masked, scenario_history(history, torch.Generator().manual_seed(71)))
    rates = (masked[:, 1:, 2] == 0).float().mean(1)
    groups = torch.bucketize(rates, torch.tensor([.125, .375, .75]))
    assert sorted(groups.bincount().tolist()) == [10, 10, 10, 11]
    assert torch.equal(masked[:, 0], history[:, 0])
    masked[..., 2] = 43
    assert torch.equal(masked, history)


def test_mobile_selection_prefers_joint_then_lower_loss():
    from native_runner.training.replay252k.train import MOBILE_SCENARIOS, selection_key

    def row(hit, loss):
        dev = {key: dict(plays=100, joint=hit, card_nll=1., cell_nll=loss-1)
               for key in MOBILE_SCENARIOS}
        return dict(dev=dev, mobile_joint=hit, score=loss, train_recipe=dict(scenarios=MOBILE_SCENARIOS))

    assert selection_key(row(.09, 5.1)) < selection_key(row(.08, 5.))
    assert selection_key(row(.09, 5.)) < selection_key(row(.09, 5.1))
    assert selection_key(dict(score=5.)) < selection_key(dict(score=5.1))
    bad = row(.09, 5.)
    bad["dev"]["mobile_quarter"]["joint"] = .1
    with pytest.raises(ValueError, match="联合命中率"):
        selection_key(bad)
    del bad["dev"]["mobile_all_missing"]
    with pytest.raises(ValueError, match="场景验证异常"):
        selection_key(bad)


def test_scenario_evaluation_uses_same_targets_in_all_modes():
    from native_runner.training.replay252k.model import Policy
    from native_runner.training.replay252k.train import MOBILE_SCENARIOS, evaluate_scenarios, mobile_joint

    z = np.array([[2, 2, 123, 10], [3, 1, 456, 20], [2, 2, 89, 30]])
    n = np.array([len(z)])
    tables = [pack(z, n, mode, "cpu") for mode in (False, True)]
    metrics = evaluate_scenarios(Policy(), tables, np.array([0]), n, opponent=None,
                                 spell_table=None, scenarios=MOBILE_SCENARIOS)
    assert metrics.keys() == {"complete", *MOBILE_SCENARIOS}
    assert all(row["plays"] == 2 for row in metrics.values())
    assert mobile_joint(metrics) == np.mean([metrics[name]["joint"] for name in MOBILE_SCENARIOS])
    metrics["mobile_all_missing"]["plays"] -= 1
    with pytest.raises(ValueError, match="场景验证异常"):
        mobile_joint(metrics)


@pytest.mark.parametrize("name", ["mobile_quarter", "mobile_all_missing"])
def test_extra_scenarios_require_opponent_and_spell_validation(name):
    from native_runner.training.replay252k import spells
    from native_runner.training.replay252k.opponent import report
    from native_runner.training.replay252k.train import MOBILE_SCENARIOS, validate_opponent_record

    record = dict(epoch=1, train_mask={}, train_recipe=dict(scenarios=MOBILE_SCENARIOS),
                  train_opponent=report(torch.ones(2, 3)),
                  train_spells=spells.training_report(torch.tensor([2., 1., 1., 1., 1., 1.])),
                  dev={mode: dict(plays=2, opponent=report(torch.ones(2, 3)), spells=spells.report(torch.ones(9)))
                       for mode in ("complete", *MOBILE_SCENARIOS)})
    validate_opponent_record(record)
    spells.validate_record(record)
    record["dev"][name]["opponent"]["recent_four"]["labels"] = 0
    with pytest.raises(ValueError, match="recent_four"):
        validate_opponent_record(record)
    record["dev"][name]["spells"]["joint"] = float("nan")
    with pytest.raises(ValueError, match="法术"):
        spells.validate_record(record)
