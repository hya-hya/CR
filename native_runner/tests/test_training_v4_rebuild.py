from dataclasses import replace

import pytest
import torch

from native_runner.contracts import ActionKind, ActionV1, TargetKind
from native_runner.crx_engine.re.hog_il_produce import _lane_window, issue_timed_actions
from native_runner.tests.test_training_v4_model import _batch, _model
from native_runner.tests.test_training_v4_ppo_expert_bc import _one_action, _wait_actions
from native_runner.training.v4 import training_core
from native_runner.training.v4.expert import TimedExpertActionV4, group_expert_action_windows
from native_runner.training.v4.imitation import ILSequenceV4, _prior_adjusted_gate_log_prob, imitation_loss
from native_runner.training.v4.imitation_validation import validation_metrics, validation_sums
from native_runner.training.v4.learning import evaluate_recurrent_sequence
from tools.rebuild_hog_training_cache import _CacheClockMismatch, _cached_ticks, _verified_debit


def _source_action(owner: int, tick: int, card_id: int) -> TimedExpertActionV4:
    return TimedExpertActionV4(tick, ActionV1(
        owner=owner, kind=ActionKind.PLAY_CARD, hand_slot=0, card_id=card_id,
        target_kind=TargetKind.GRID, target_grid=(2, 3),
    ))


def test_source_timing_uses_command_issue_before_deal_rotation():
    units = _source_action(0, 153, 26000021)
    spell = _source_action(1, 174, 28000000)
    windows = group_expert_action_windows(issue_timed_actions((units, spell)))
    assert windows[(150, 0)][0].source_tick == 150
    assert windows[(150, 1)][0].source_tick == 151
    assert units.source_tick == 153 and spell.source_tick == 174


def test_source_hand_keeps_owner_zero_and_normalizes_owner_one():
    raw = {"players": [
        {"owner": None, "hand": []},
        {"owner": 0, "hand": [{"cardId": 26000021, "handIndex": 2}]},
        {"owner": 1, "hand": [{"cardId": 26000021, "handIndex": 3}]},
    ]}
    (owner0,) = _lane_window((_source_action(0, 150, 26000021),), 0, raw)
    (owner1,) = _lane_window((_source_action(1, 150, 26000021),), 1, raw)
    assert (owner0.owner, owner0.action.hand_slot, owner0.action.target_grid) == (0, 2, (2, 3))
    assert (owner1.owner, owner1.action.hand_slot, owner1.action.target_grid) == (0, 3, (15, 28))


def _sequence() -> ILSequenceV4:
    valid = torch.ones(2, 1, dtype=torch.bool)
    return ILSequenceV4(
        (_batch(1), _batch(1)), (_one_action(1), _wait_actions(1)),
        torch.tensor([[True], [False]]), valid, torch.zeros(2, 1),
        gate_loss_mask=torch.tensor([[False], [True]]),
    )


def test_offline_rebuild_requires_exact_pre_execution_clock_and_debit():
    sequence = _sequence()
    for tick, batch in zip((90, 95), sequence.observations, strict=True):
        batch.match_scalars[0, 0] = (6000 - tick) / 6000
        batch.match_scalars = batch.match_scalars.half()
    assert _cached_ticks(sequence).tolist() == [90, 95]
    sequence.observations[1].match_scalars[0, 0] = (6000 - 100) / 6000
    with pytest.raises(_CacheClockMismatch):
        _cached_ticks(sequence)
    assert _verified_debit(4.0, 8.0, 4.2)
    assert not _verified_debit(4.0, 8.0, 8.0)
    assert not _verified_debit(4.0, 8.0, 2.1)


def test_gate_prior_correction_preserves_calibrated_optimum_under_act_weighting():
    probability = 0.05
    act_weight = 8.0
    logit = torch.logit(torch.tensor(probability, dtype=torch.float64)).requires_grad_()
    log_probs = torch.stack((torch.nn.functional.logsigmoid(-logit), torch.nn.functional.logsigmoid(logit)))
    corrected = _prior_adjusted_gate_log_prob(log_probs, torch.tensor([0, 1]), act_weight)
    weights = torch.tensor([1 - probability, probability * act_weight], dtype=logit.dtype)
    (gradient,) = torch.autograd.grad(-(weights * corrected).sum(), (logit,))
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=1e-12)
    hard_wait = _prior_adjusted_gate_log_prob(torch.zeros(1), torch.zeros(1, dtype=torch.long), act_weight)
    torch.testing.assert_close(hard_wait, torch.zeros_like(hard_wait))


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_unverified_expert_action_masks_every_action_head_but_keeps_value(backend):
    previous = training_core.training_ops
    training_core.configure_training_core(backend)
    try:
        sequence = _sequence()
        model = _model().eval()
        with torch.no_grad():
            evaluation = evaluate_recurrent_sequence(
                model, sequence.observations, sequence.actions, sequence.episode_start,
            )
        original = imitation_loss(sequence, evaluation)
        trusted = imitation_loss(sequence, evaluation, trusted_actions_only=True)
        assert int(original.candidate_count) == 1
        assert [int(getattr(trusted, field)) for field in (
            "candidate_count", "target_count", "delay_count", "continue_count",
        )] == [0, 0, 0, 0]
        assert int(trusted.gate_count) == 1 and int(trusted.value_count) == 2
        metrics = validation_metrics(validation_sums(sequence, evaluation))
        assert metrics["gate_act_frames"] == 0 and metrics["gate_wait_frames"] == 1
        assert metrics["act_decision_nll"] is None
        assert metrics["timing_nll"] is None
        complete = validation_metrics(validation_sums(
            replace(sequence, gate_loss_mask=sequence.valid_mask), evaluation,
        ))
        assert complete["gate_act_frames"] == complete["delay_count"] == 1
        assert complete["timing_nll"] == pytest.approx(complete["gate_nll"] + complete["delay"] / 2)
    finally:
        training_core.training_ops = previous
