"""速猪分路编码器、分片驻留和两次出牌的跨路径回归。"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from native_runner.tests.test_training_v4_fast_cache import _fixture, _pad_il_observation
from native_runner.tests.test_training_v4_model import _batch, _model, _permuted_candidates
from native_runner.tests.test_training_v4_ppo_expert_bc import _one_action
from native_runner.training.v4 import train_imitation_cache as trainer
from native_runner.training.v4 import training_core
from native_runner.training.v4.cache import ILCacheShardV1, assert_il_sequences_exact
from native_runner.training.v4.checkpoint import (
    load_actor_critic_checkpoint,
    load_checkpoint_model_config,
    save_actor_critic_checkpoint,
)
from native_runner.training.v4.config import ModelConfigV4
from native_runner.training.v4.decoding import ShadowCandidateLegality
from native_runner.training.v4.model import UniversalCardPolicyV4


def _lane_model(*, anticipation=False):
    reference = _model()
    return UniversalCardPolicyV4(
        reference.catalog,
        ability_catalog=reference.ability_catalog,
        entity_archetype_catalog=reference.entity_archetype_catalog,
        effect_catalog=reference.effect_catalog,
        mechanic_profile_catalog=reference.mechanic_profile_catalog,
        config=replace(ModelConfigV4(location_head_stable=True).with_lane_encoder(), anticipation=anticipation),
    )


def test_lane_padding_permutation_and_checkpoint(tmp_path):
    torch.manual_seed(82)
    model = _lane_model().eval()
    batch = _batch()
    state = model.initial_state(2)
    act = _one_action(2)
    with torch.no_grad():
        original = model.evaluate_actions(batch, state, act)
        padded = _pad_il_observation(batch)
        padded.candidates = _permuted_candidates(batch.candidates, torch.tensor([4, 1, 3, 2, 0]))
        other = model.evaluate_actions(padded, state, act)
        torch.testing.assert_close(original.log_prob, other.log_prob, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(original.next_state.hidden, other.next_state.hidden, atol=1e-5, rtol=1e-5)
        model.gate_head[-1].bias.copy_(torch.tensor([-20.0, 20.0]))
        sampled = model.sample_for_ppo_rollout(batch, state)
        replay = model.evaluate_actions(batch, state, sampled.actions)
        torch.testing.assert_close(sampled.log_prob, replay.log_prob)
    path = tmp_path / "lane.pt"
    save_actor_critic_checkpoint(path, model, training_stage="imitation", gamma_per_decision=0.99)
    assert load_checkpoint_model_config(path) == model.config
    clone = _lane_model()
    load_actor_critic_checkpoint(path, clone, map_location="cpu")
    torch.testing.assert_close(clone.state_dict(), model.state_dict())
    with pytest.raises(ValueError, match="contract"):
        load_actor_critic_checkpoint(path, _model(), map_location="cpu")


@pytest.mark.parametrize("two", [False, True])
def test_lane_fast_loss_matches_dense_and_recurrent_state(monkeypatch, two):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    torch.manual_seed(81)
    model = _lane_model()
    plan, shard = _fixture()
    shard.observations = _pad_il_observation(shard.observations)
    seq, _ = trainer._masked_chunk(
        (shard,), (plan,), start=0, time_steps=3, device=torch.device("cpu"), dummy=False, flat=True
    )
    if two:
        a = seq.actions.flat
        rows = a.gate == 1
        assert rows.any()
        a.micro_action_count[rows] = 2
        a.candidate_index[rows, 1] = 1
        a.candidate_uid[rows, 1] = 102
        a.target_cell[rows, 1] = 15
        a.delay_offset_bin[rows, 1] = 2

    def run(fast):
        model.zero_grad(set_to_none=True)
        module = trainer._DistributedImitationModule(model, fast_il=fast)
        ev = module(seq, model.initial_state(3), validate=True, preencode_observations=fast)
        loss = trainer.imitation_loss(seq, ev, gate_prior_correction=True, trusted_actions_only=True)
        loss.total.backward()
        grad = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        return (
            ev.log_prob.detach(),
            ev.final_state.hidden.detach(),
            ev.final_state.cell.detach(),
            loss.total.detach(),
            grad,
        )

    torch.testing.assert_close(run(True), run(False), atol=2e-5, rtol=2e-4)


def test_initial_mask_agrees_with_empty_shadow():
    batch = _batch()
    a = batch.candidates
    a.placement[0, 0] = False
    a.elixir[0] = 4
    shadow = ShadowCandidateLegality(a, ModelConfigV4())
    torch.testing.assert_close(shadow.initial_mask(a), shadow.candidate_mask())
    assert shadow.initial_mask(a).tolist() == [[False, True, True, False, False], [False] * 5]


@pytest.mark.parametrize(
    "backend",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="无 CUDA 设备"))],
)
def test_staging_matches_host_batch(backend):
    plan, fixture = _fixture()
    shard = ILCacheShardV1.__new__(ILCacheShardV1)
    shard.__dict__.update(vars(fixture))
    del shard.load_batch
    device = torch.device(backend)
    staged = shard.stage(device)
    assert shard.observations.match_scalars.device.type == "cpu"
    assert staged.observations.match_scalars.device.type == backend
    for start in (0, 1, 2):
        kwargs = {"start": start, "time_steps": 3, "device": device, "flat": True, "dummy": False}
        a, n = trainer._masked_chunk((shard,), (plan,), **kwargs)
        b, m = trainer._masked_chunk((staged,), (plan,), **kwargs)
        assert n == m
        assert_il_sequences_exact(a, b)


def test_two_loaders_preserve_group_order(monkeypatch):
    from threading import Event

    first, _ = _fixture()
    plans = [replace(first, summary_path=Path(str(i))) for i in range(4)]
    later = Event()

    def load(paths, *, workers):
        if paths[0] == Path("1"):
            assert later.wait(5)
        elif paths[0] == Path("2"):
            later.set()
        return tuple(paths)

    monkeypatch.setattr(trainer, "load_il_cache_shards", load)
    result = trainer._iter_loaded_groups(
        [(p,) for p in plans],
        first_group=1,
        rank=0,
        shards_per_rank=1,
        dummy_plan=first,
        load_workers=1,
        prefetch=True,
        prefetch_depth=2,
    )
    assert [r[4][0] for r in result] == [p.summary_path for p in plans[1:]]


def test_staged_validation_covers_partial_block_and_preserves_action_checks(monkeypatch):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    plan, shard = _fixture()
    model = _lane_model()
    shard.observations = _pad_il_observation(shard.observations).to_storage()
    trainer._validate_staged_observations(model, shard, block_size=4)
    seq, _ = trainer._masked_chunk(
        (shard,), (plan,), start=0, time_steps=3, device=torch.device("cpu"), dummy=False, flat=True
    )
    module = trainer._DistributedImitationModule(model, fast_il=True)
    kwargs = {"validate": True, "preencode_observations": True}
    reference = module(seq, model.initial_state(3), **kwargs)
    staged = module(seq, model.initial_state(3), observations_prevalidated=True, **kwargs)
    torch.testing.assert_close(staged.log_prob, reference.log_prob, atol=0, rtol=0)
    seq.actions.flat.target_cell[seq.actions.flat.gate == 1, 0] = 1000
    with pytest.raises(ValueError):
        module(seq, model.initial_state(3), observations_prevalidated=True, **kwargs)
    shard.observations.groups.child_features[-1, -1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        trainer._validate_staged_observations(model, shard, block_size=4)


def test_paired_report_counts_frames_and_expert_actions_separately():
    from tools.compare_hog26 import paired_report

    # 两局长短不同，按有效帧聚合，置信区间按整局抽样。
    base = torch.tensor([[8, 1, 4, 3, 1, 1, 1, 0, 0, 0], [2, 1, 2, 1, 1, 1, 1, 1, 0, 1]], dtype=torch.float64)
    new = base.clone()
    new[:, 2] -= new[:, 0] * 0.1
    new[:, 7] = 1
    report = paired_report(base, new, draws=500)
    assert report["metrics"]["decision_nll"]["baseline"] == pytest.approx(0.6)
    assert report["metrics"]["decision_nll"]["ci95"] == pytest.approx([-0.1, -0.1])
    assert report["metrics"]["card_accuracy"]["delta"] == 0.5
    new[1, 1] = 0
    with pytest.raises(ValueError):
        paired_report(base, new)


def test_identical_models_have_zero_paired_difference(monkeypatch):
    from tools.compare_hog26 import evaluate_pair

    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    plan, shard = _fixture()
    monkeypatch.setattr(trainer, "load_il_cache_shards", lambda paths, **kwargs: (shard,))
    model = _lane_model().eval()
    a, b = evaluate_pair((model, model), (plan,), device=torch.device("cpu"), steps=2, lanes=3)
    assert sorted(a) == sorted(b) == ["a", "b"]
    assert int(a["a"][0] + a["b"][0]) == int(shard.gate_loss_mask.sum())
    for tag in a:
        torch.testing.assert_close(a[tag], b[tag], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="无 CUDA 设备")
@torch.inference_mode()
def test_lane_graph_replay_matches_eager_after_state_and_input_change():
    from native_runner.training.v4.policy_session import _DeterministicCudaGraphV4

    torch.manual_seed(87)
    device = torch.device("cuda:0")
    model = _lane_model().eval().to(device)
    model.gate_head[-1].bias.copy_(torch.tensor([-20.0, 20.0], device=device))
    graph = _DeterministicCudaGraphV4(device)
    state = model.initial_state(1, device=device)
    batch = _batch(1)
    for first in (True, False):
        start = torch.tensor([first], device=device)
        expected = model.act(
            batch.to_model_input(device), state, episode_start=start, validate=True, include_gate_diag=True
        )
        actual = graph.run(model, batch, state, start)
        torch.testing.assert_close(expected.actions.candidate_uid, actual.actions.candidate_uid)
        torch.testing.assert_close(expected.actions.target_cell, actual.actions.target_cell)
        torch.testing.assert_close(expected.log_prob, actual.log_prob, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(expected.gate_diag.probs, actual.gate_diag.probs)
        torch.testing.assert_close(expected.next_state.hidden, actual.next_state.hidden, atol=1e-5, rtol=1e-5)
        state = expected.next_state
        batch.match_scalars[:, 0] *= 0.5
        batch.candidates.elixir.zero_()


def test_anticipation_respects_uid_gaps_and_episode_boundaries():
    from native_runner.training.v4.forecast import future_labels

    plan, shard = _fixture()
    seq, _ = trainer._masked_chunk(
        (shard,), (plan,), start=0, time_steps=5, device=torch.device("cpu"), dummy=False, flat=True
    )
    horizons = torch.tensor([1, 2, 4])
    labels = future_labels(seq, horizons)
    assert labels[0].tolist() == [[2, 2, 2], [2, 2, 2], [-1, -1, -1]]
    assert labels[1, 1].tolist() == [0, -1, -1]
    assert labels[2, 2].tolist() == [0, 2, 2]
    assert labels[-1].tolist() == [[-1] * 3] * 3
    # 同一 UID 随候选换序后仍引用原牌。未见足够的等待帧则不能标为等待。
    a = seq.actions.flat
    a.candidate_index[a.gate == 1, 0] = 1
    torch.testing.assert_close(future_labels(seq, horizons), labels)
    seq.episode_start[3, 2] = True
    assert future_labels(seq, horizons)[2, 2].tolist() == [-1, -1, -1]
    a.candidate_uid[3, 0] = 999
    assert future_labels(seq, horizons)[0, 0].tolist() == [-1, -1, -1]


def test_anticipation_uses_causal_state_and_only_trains_on_supported_targets(monkeypatch):
    from native_runner.training.v4.forecast import anticipation_loss, future_labels

    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    torch.manual_seed(79)
    model = _lane_model(anticipation=True)
    plan, shard = _fixture()
    seq, _ = trainer._masked_chunk(
        (shard,), (plan,), start=0, time_steps=5, device=torch.device("cpu"), dummy=False, flat=True
    )
    module = trainer._DistributedImitationModule(model, fast_il=True)

    def evaluate():
        return module(seq, model.initial_state(3), validate=True, preencode_observations=True)

    ev = evaluate()
    labels = future_labels(seq, model.horizons)
    loss = anticipation_loss(ev.anticipation_logits, labels)
    assert loss.isfinite() and loss > 0
    loss.backward()
    assert model.anticipation_head.weight.grad.norm() > 0
    assert model.input_projection[0].weight.grad.norm() > 0
    assert model.candidate_query.weight.grad is None
    empty = torch.randn_like(ev.anticipation_logits, requires_grad=True)
    zero = anticipation_loss(empty, labels.new_full(labels.shape, -1))
    zero.backward()
    assert zero.item() == 0 and not empty.grad.any()
    seq.observations.flat.match_scalars[6:, 0] += 0.5
    changed = evaluate()
    torch.testing.assert_close(changed.anticipation_logits[:2], ev.anticipation_logits[:2])
    torch.testing.assert_close(changed.log_prob[:2], ev.log_prob[:2])
    model.eval()
    assert evaluate().anticipation_logits is None
