"""速猪变长批次的缓存、循环状态、监督与梯度回归。"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from native_runner.tests.test_training_v4_model import _batch, _model
from native_runner.tests.test_training_v4_ppo_expert_bc import _one_action, _wait_actions
from native_runner.training.v4 import train_imitation_cache as trainer, training_core
from native_runner.training.v4.cache import ILCacheShardV1, assert_il_sequences_exact
from native_runner.training.v4.tensors import RecurrentPolicyStateV4, TimeMajorRecords, concatenate_tensor_records


def _fixture():
    # 双侧第一局中途结束一侧，第二局保留到最后。
    plan = trainer.ShardTrainingPlanV1(Path("test"), (
        trainer.ReplayUnitV1("a", (2, 0), (2, 3)),
        trainer.ReplayUnitV1("b", (1,), (5,)),
    ))
    descriptors = [
        SimpleNamespace(offset=s, length=n, sequence_id=str(i), natural_time=True,
                        gate_loss_mask_present=True, value_loss_mask_present=True)
        for i, (s, n) in enumerate(((0, 3), (3, 5), (8, 2)))
    ]
    t = torch.arange(10)[:, None]
    shard = SimpleNamespace(
        descriptors=descriptors, observations=_batch(1).index_select(torch.zeros(10, dtype=torch.long)),
        actions=concatenate_tensor_records(tuple(_one_action(1) if i % 2 else _wait_actions(1) for i in range(10))),
        episode_start=(t == 0) | (t == 3) | (t == 8), valid_mask=t >= 0, returns=t.float() / 10,
        gate_loss_mask=t != 4, value_loss_mask=t != 2,
    )
    shard.load_batch = ILCacheShardV1.load_batch.__get__(shard)
    return plan, shard


def test_compact_state_tracks_original_rows():
    plan, _ = _fixture()
    x = torch.arange(6).reshape(3, 2)
    state = RecurrentPolicyStateV4(x, x + 10)
    assert trainer._compact_plan(plan, state, 0)[1] is state
    plan, state = trainer._compact_plan(plan, state, 2)
    assert plan.sequence_indices == (0, 1)
    assert torch.equal(state.hidden, x[1:])
    plan, state = trainer._compact_plan(plan, state, 3)
    assert plan.sequence_indices == (1,)
    assert torch.equal(state.cell, x[2:] + 10)
    with pytest.raises(ValueError):
        trainer._compact_plan(plan, state, 5)


def test_flat_cache_preserves_padding_and_masks():
    plan, shard = _fixture()
    for start, dummy in ((0, False), (2, False), (0, True)):
        kw = dict(start=start, time_steps=4, device=torch.device("cpu"), dummy=dummy)
        old, count = trainer._masked_chunk((shard,), (plan,), **kw)
        new, actual = trainer._masked_chunk((shard,), (plan,), flat=True, **kw)
        assert count == actual
        assert_il_sequences_exact(old, new)
        assert isinstance(new.actions, TimeMajorRecords)
        assert torch.equal(new.actions[-1].gate, old.actions[-1].gate)
        assert len(new.observations[::-2]) == 2
        with pytest.raises(IndexError):
            new.actions[-5]
        with pytest.raises(ValueError):
            replace(new, actions=replace(new.actions, batch_size=2)).validate()


@pytest.mark.parametrize(("multi", "backend"), [
    (False, "cpu"), (True, "cpu"),
    pytest.param(True, "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="当前环境无 CUDA 设备")),
])
def test_compact_loss_gradient_and_validation(monkeypatch, multi, backend):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    torch.manual_seed(3)
    device = torch.device(backend)
    model = _model().to(device)
    module = trainer._DistributedImitationModule(model)

    def run(compact):
        plan, shard = _fixture()
        plans = (replace(plan, units=plan.units[:1]), plan) if multi else (plan,)
        shards = (shard,) * len(plans)
        state = model.initial_state(sum(len(p.sequence_lengths) for p in plans), device=device)
        output = []
        for start in (0, 2, 4):
            if compact:
                plans, state = trainer._compact_group(plans, state, start)
            seq, count = trainer._masked_chunk(
                shards, plans, start=start, time_steps=min(2, 5 - start) if compact else 2,
                device=device, dummy=False, flat=compact,
            )
            model.zero_grad(set_to_none=True)
            ev = module(seq, state, validate=True, preencode_observations=True)
            loss = trainer.imitation_loss(seq, ev, gate_prior_correction=True, trusted_actions_only=True)
            loss.total.backward()
            state = ev.final_state.detach()
            gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
            output.append((count, loss.total.detach(), gradients, trainer.validation_sums(seq, ev).detach()))
        return output

    # 不同批量的卷积可能使用不同的 TF32 内核，梯度等价性按完整 FP32 比较。
    with torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled, benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic, allow_tf32=False,
    ):
        torch.testing.assert_close(run(True), run(False), atol=1e-5, rtol=1e-4)


def test_validation_keeps_callback_alignment(monkeypatch):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    plan, shard = _fixture()
    monkeypatch.setattr(trainer, "load_il_cache_shards", lambda paths: (shard,))
    module = trainer._DistributedImitationModule(_model())
    kwargs = dict(device=torch.device("cpu"), rank=0, world_size=1, time_steps=2, autocast_dtype=None)
    chunks = []
    original = trainer._evaluate_cache(module, (plan,), **kwargs)
    compact = trainer._evaluate_cache(module, (plan,), compact_batches=True, **kwargs)
    with_callback = trainer._evaluate_cache(
        module, (plan,), compact_batches=True,
        on_chunk=lambda tags, seq, ev: chunks.append((tags, tuple(ev.value.shape))), **kwargs,
    )
    assert module.training
    assert chunks == [(("a", "a", "b"), (2, 3))] * 3
    assert original == with_callback
    assert compact == pytest.approx(original, rel=1e-5, abs=1e-6)


def test_cross_shard_dynamic_capacity_and_optional_masks():
    from native_runner.tests.test_training_v4_padding import _effects

    plan, left = _fixture()
    _, right = _fixture()
    right.observations = replace(
        right.observations, active_effects=_effects(3).index_select(torch.zeros(10, dtype=torch.long)),
    )
    for descriptor in right.descriptors:
        descriptor.value_loss_mask_present = False
    plans = (replace(plan, units=plan.units[:1]), plan)
    kwargs = dict(device=torch.device("cpu"), start=0, time_steps=4, dummy=False)
    old, expected = trainer._masked_chunk((left, right), plans, **kwargs)
    new, actual = trainer._masked_chunk((left, right), plans, flat=True, **kwargs)
    assert isinstance(new.observations, TimeMajorRecords)
    assert actual == expected
    assert_il_sequences_exact(old, new)

    rows = torch.arange(5)[:, None]
    state = RecurrentPolicyStateV4(rows, rows + 10)
    plans, state = trainer._compact_group(plans, state, 2)
    assert state.hidden.tolist() == [[1], [3], [4]]
    plans, state = trainer._compact_group(plans, state, 3)
    assert not plans[0].units and state.cell.tolist() == [[14]]
    tail, count = trainer._masked_chunk((left, right), plans, flat=True, **(kwargs | {"start": 3}))
    assert count == 2 and tail.value_loss_mask is None


def test_adaptive_time_budget():
    plan = trainer.ShardTrainingPlanV1(Path("test"), (
        trainer.ReplayUnitV1("a", (0, 1), (2, 3)),
        trainer.ReplayUnitV1("b", (2,), (13,)),
    ))
    assert list(trainer._chunk_ranges((plan,), 2, 5)) == [(0, 2), (2, 3), (5, 5), (10, 3)]
    assert list(trainer._chunk_ranges((plan,), 2)) == [(i, min(2, 13 - i)) for i in range(0, 13, 2)]


@pytest.mark.parametrize("multi", [False, True])
def test_chunk_prefetch_preserves_sequence_and_state_rows(multi):
    from concurrent.futures import ThreadPoolExecutor

    plan, shard = _fixture()
    plans = (replace(plan, units=plan.units[:1]), plan) if multi else (plan,)
    spans = list(trainer._chunk_ranges(plans, 2, 4))

    def collect(loader):
        return list(trainer._training_chunks(
            (shard,) * len(plans), plans, spans, torch.device("cpu"),
            compact=True, steps=2, dummy=False, loader=loader,
        ))

    with ThreadPoolExecutor(1) as loader:
        actual = collect(loader)
    assert sum(row[1] for row in actual) == sum(p.owner_frames for p in plans)
    for (seq, frames, keep), (ref, n, rows) in zip(actual, collect(None), strict=True):
        assert (frames, keep) == (n, rows)
        assert_il_sequences_exact(ref, seq)


def test_prefetch_reindexes_against_previous_state():
    from concurrent.futures import ThreadPoolExecutor

    plan, shard = _fixture()
    with ThreadPoolExecutor(1) as pool:
        rows = [keep for _, _, keep in trainer._training_chunks(
            (shard,), (plan,), trainer._chunk_ranges((plan,), 1),
            torch.device("cpu"), compact=True, steps=1, dummy=False, loader=pool,
        )]
    assert rows == [None, None, [1, 2], [1], None]


def test_validation_lanes_preserve_pairs_and_order():
    plan, _ = _fixture()
    batches = list(trainer._validation_batches(plan, 2))
    assert [batch.sequence_indices for batch in batches] == [(2, 0), (1,)]
    assert list(trainer._validation_batches(plan, 3)) == [plan]


def _pad_il_observation(batch):
    from dataclasses import fields
    from native_runner.training.v4.tensors import tensor_padding_value

    def pad(record):
        result = {}
        for field in fields(record):
            x = getattr(record, field.name)
            tail = x.new_full((x.shape[0], 4, *x.shape[2:]), tensor_padding_value(record, field.name))
            result[field.name] = torch.cat((x, tail), dim=1)
        return replace(record, **result)

    return replace(batch, **{name: pad(getattr(batch, name))
                             for name in ("groups", "events", "active_effects", "relation_edges")})


def test_trim_preserves_holes_and_references():
    batch = _pad_il_observation(_batch(1))
    batch.groups.mask[0, 4] = True
    batch.events.target_token_index[0, 0] = 28
    batch.candidates.source_child_index[0, 0] = 6
    result = batch.trim_il_padding()
    assert result.groups.mask.tolist() == [[True, True, True, False, True, False]]
    assert result.groups.child_mask.shape[1] == 7
    assert result.events.mask.shape[1] == 2
    assert result.relation_edges.mask.shape[1] == 3
    assert batch.groups.mask.shape[1] == 7


@pytest.mark.parametrize("reset", [False, True])
def test_fast_il_preserves_gradients_and_resets(monkeypatch, reset):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    torch.manual_seed(71)
    plan, shard = _fixture()
    shard.observations = _pad_il_observation(shard.observations)
    seq, _ = trainer._masked_chunk((shard,), (plan,), start=0, time_steps=3,
                                   device=torch.device("cpu"), dummy=False, flat=True)
    seq.episode_start[1, 1] = reset
    model = _model()
    state = model.initial_state(3, device=torch.device("cpu"))

    def run(fast):
        model.zero_grad(set_to_none=True)
        module = trainer._DistributedImitationModule(model, fast_il=fast)
        ev = module(seq, state, validate=True, preencode_observations=True)
        loss = trainer.imitation_loss(seq, ev, gate_prior_correction=True, trusted_actions_only=True)
        loss.total.backward()
        gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        return (loss.total.detach(), ev.final_state.hidden.detach(), ev.final_state.cell.detach(),
                trainer.validation_sums(seq, ev).detach(), gradients)

    torch.testing.assert_close(run(True), run(False), atol=1e-5, rtol=1e-4)
    seq.observations.flat.groups.features[0, -1, 0] = 1.0
    with pytest.raises(ValueError):
        run(True)


def test_anonymous_tensor_mapping(monkeypatch):
    import os
    from safetensors.torch import save
    from native_runner.training.v4 import cache

    if not hasattr(os, "memfd_create") or not Path("/proc/self/fd").is_dir():
        pytest.skip("需要 Linux 匿名内存文件")
    monkeypatch.setattr(cache, "_MEMFD_MIN_BYTES", 0)
    tensors = {"ids": torch.arange(7), "mask": torch.tensor([True, False]), "empty": torch.empty(0)}
    container = b"header" + save(tensors)
    mapped = cache._load_tensor_payload(container, 6)
    torch.testing.assert_close(mapped, tensors, rtol=0, atol=0)
    mapped["ids"][0] = -1

    def denied(*args):
        raise PermissionError

    monkeypatch.setattr(os, "memfd_create", denied)
    torch.testing.assert_close(cache._load_tensor_payload(container, 6), tensors, rtol=0, atol=0)


def test_fast_validation_prefetch(monkeypatch):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    plan, shard = _fixture()
    module = trainer._DistributedImitationModule(_model())
    monkeypatch.setattr(trainer, "load_il_cache_shards", lambda paths, **kwargs: (shard,))
    options = dict(device=torch.device("cpu"), rank=0, world_size=1, time_steps=3,
                   autocast_dtype=None, compact_batches=True, validation_lanes=3)
    original = trainer._evaluate_cache(module, (plan, plan), **options)
    module.fast_il = True
    fast = trainer._evaluate_cache(module, (plan, plan), **options)
    assert fast == pytest.approx(original, rel=1e-5, abs=1e-6)
    assert module.training
