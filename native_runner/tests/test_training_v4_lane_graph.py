"""稀疏速猪批次与通用 V4 路径的对照，保留逐轨迹掩码与位置。"""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from native_runner.tests.test_training_v4_fast_cache import _fixture
from native_runner.tests.test_training_v4_lane_encoder import _lane_model
from native_runner.training.v4 import lane_batches as batches
from native_runner.training.v4 import lane_graph as graph
from native_runner.training.v4 import train_imitation_cache as tr
from native_runner.training.v4 import training_core
from native_runner.training.v4.tensors import tensor_padding_value


def _example(monkeypatch, device="cpu"):
    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    monkeypatch.setattr(batches, "BUCKETS", (batches.Capacity(16, 64, 24, 32, 10),))
    torch.manual_seed(6)
    policy = _lane_model(anticipation=True).to(device)
    plan, shard = _fixture()
    obs = shard.observations
    obs.candidates.source_group_index.fill_(-1)
    obs.candidates.source_child_index.fill_(-1)
    for rec, count in ((obs.candidates, 6), (obs.groups, 48)):
        for field in fields(rec):
            x = getattr(rec, field.name)
            if x.ndim < 2:
                continue
            tail = x.new_full((len(x), count - x.shape[1], *x.shape[2:]), tensor_padding_value(rec, field.name))
            setattr(rec, field.name, torch.cat((x, tail), 1))
    # 边、事件引用空位，子体和组并非一对一。
    obs.relation_edges.target[0, 0] = 29
    obs.events.source_group_index[2, 0] = 6
    obs.groups.features[:, :3].normal_()
    obs.events.features.normal_()
    obs.groups.child_features[:, :5].normal_()
    obs.match_scalars.normal_()
    shard.observations = obs.to_storage()
    policy.validate_observation(shard.observations.to_model_input("cpu"))
    batches.validate_lane_shard(policy, shard)
    seq, _ = tr._masked_chunk(
        (shard,), (plan,), start=0, time_steps=3, device=torch.device(device), dummy=False, flat=True
    )
    return policy, shard, seq


_OPTIONS = SimpleNamespace(
    gate_prior_correction=True, gate_act_weight=8.0, delay_neighbor_weight=0.02, anticipation_weight=0.45
)


def _reference(policy, seq, state, timing_weight=1.0):
    weights = tr.ILLossWeightsV4.for_timing(timing_weight)
    ev = tr._DistributedImitationModule(policy, fast_il=True)(seq, state, validate=True, preencode_observations=True)
    losses = tr.imitation_loss(
        seq, ev, weights=weights, gate_prior_correction=True, trusted_actions_only=True, gate_act_weight=8.0, delay_neighbor_weight=0.02
    )
    loss, stats = tr._distributed_loss(losses, weights, world_size=1)
    aux = tr.anticipation_loss(ev.anticipation_logits, tr.future_labels(seq, policy.horizons))
    return ev.final_state, loss + 0.45 * aux, stats, aux


def _grads(policy):
    return {k: p.grad.clone() for k, p in policy.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("timing_weight", [1.0, 1.5])
def test_sparse_loss_and_gradients(monkeypatch, wait, timing_weight):
    model, _, seq = _example(monkeypatch)
    model.config = replace(model.config, delay_phase=True)
    model.delay_phase_bias = torch.nn.Parameter(torch.randn(2, 5) * 0.1)
    if wait:
        from native_runner.tests.test_training_v4_ppo_expert_bc import _wait_actions

        seq = replace(seq, actions=replace(seq.actions, flat=_wait_actions(seq.time_steps * seq.batch_size)))
    batch = batches.prepare_batch(model, seq, storage_dtype=torch.float16)
    x = batch.inputs()
    state = model.initial_state(seq.batch_size)
    _, expected, stats, aux = _reference(model, seq, state, timing_weight)
    expected.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    encoded = graph.encode(model.lane_encoder, x)
    inputs = model._core_input(encoded)[:9].view(3, 3, -1)
    hidden, _, _ = training_core.training_ops.recurrent_sequence(
        inputs, state.hidden, state.cell, seq.episode_start[0], model.lstm_core.sequence_weights(), True
    )
    hidden = batches._pad(hidden.flatten(0, 1), batch.capacity.frames)
    options = SimpleNamespace(**vars(_OPTIONS), timing_weight=timing_weight)
    loss, actual_stats, actual_aux = graph.objective(model, x, encoded, hidden, options)
    loss.backward()
    torch.testing.assert_close(actual_stats, stats, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(aux, actual_aux)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(_grads(model), grads, atol=1e-5, rtol=2e-4)


def test_sparse_rejects_incompatible_or_corrupt_inputs(monkeypatch):
    policy, shard, seq = _example(monkeypatch)
    seq.episode_start[1, 0] = True
    with pytest.raises(ValueError, match="局中重置"):
        batches.prepare_batch(policy, seq)
    shard.actions.target_cell[1, 0] = -1
    with pytest.raises(ValueError, match="落点"):
        batches.validate_lane_shard(policy, shard)
    shard.actions.target_cell[1, 0] = 0
    shard.actions.candidate_uid[1, 0] = 999
    with pytest.raises(ValueError, match="UID"):
        batches.validate_lane_shard(policy, shard)
    shard.observations.candidates.source_child_index[0, 0] = 1
    with pytest.raises(ValueError, match="实体来源"):
        batches.validate_lane_shard(policy, shard)


def test_dual_action_is_rejected_before_packing(monkeypatch):
    policy, shard, _ = _example(monkeypatch)
    a = shard.actions
    a.micro_action_count[1] = 2
    a.candidate_index[1, 1] = 1
    a.candidate_uid[1, 1] = 102
    a.target_cell[1, 1] = 15
    a.delay_offset_bin[1, 1] = 4
    with pytest.raises(ValueError, match="双动作"):
        batches.validate_lane_shard(policy, shard)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 图")
def test_graph_replays_gradients_and_recurrent_state(monkeypatch):
    model, shard, seq = _example(monkeypatch, "cuda")
    # 用不同状态、标签和时间窗复用同一张图。跨块反传在 LSTM 输入和输出各断开一次。
    batch = batches.prepare_batch(model, seq)
    step = graph.StepGraph(model, batch, _OPTIONS)
    state = model.initial_state(seq.batch_size)
    for iteration in range(3):
        if iteration == 2:
            plan, _ = _fixture()
            seq, _ = tr._masked_chunk(
                (shard,), (plan,), start=0, time_steps=2, device=torch.device("cuda"), dummy=False, flat=True
            )
            # 短窗只覆盖前 6 行，之后的行在上一轮确实参与了反传。
            assert step.core_grad[6:9].ne(0).any()
        if iteration:
            seq.episode_start[0].zero_()
            seq.value_loss_mask[:, 0].zero_()
            seq.gate_loss_mask[:, 1].zero_()
            batch = batches.prepare_batch(model, seq)
        model.zero_grad(set_to_none=True)
        reference, *out = graph._eager_step(model, batch, state, _OPTIONS)
        grads = _grads(model)
        model.zero_grad(set_to_none=True)
        state, *actual = step.run(batch, state)
        assert not step.core_grad[seq.time_steps * seq.batch_size :].ne(0).any()
        torch.testing.assert_close(actual, out, atol=2e-4, rtol=1e-3)
        torch.testing.assert_close((state.hidden, state.cell), (reference.hidden, reference.cell), atol=1e-4, rtol=1e-3)
        actual_grad = _grads(model)
        assert actual_grad.keys() == grads.keys()
        # 两次反传在循环层入口合并的顺序与单图不同。逐个参数比较相对二范数，
        # 避免接近零的单个元素放大 BF16 舍入误差，同时检查所有零梯度。
        for key, expected in grads.items():
            err = (actual_grad[key] - expected).norm()
            assert err <= 0.01 * expected.norm() + 1e-6, key
        # 训练循环会原地裁剪，图重放必须完全覆盖上一轮的梯度。
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
        with torch.no_grad():
            model.gate_head[-1].bias[0].add_(0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 图")
def test_eager_oversized_then_graph_from_host(monkeypatch):
    model, _, seq = _example(monkeypatch, "cuda")
    batch = batches.prepare_batch(model, seq)
    graphs = {}
    state = model.initial_state(seq.batch_size)
    # 首批形状不适合录图。下一批能在已有参数上录图，并从主机缓存重放。
    monkeypatch.setattr(graph, "BUCKETS", ())
    expected, *values = graph.lane_step(graphs, model, batch, state, _OPTIONS)
    assert not graphs
    model.zero_grad(set_to_none=True)
    monkeypatch.setattr(graph, "BUCKETS", (batch.capacity,))
    host = replace(batch, data=batch.data.cpu())
    actual, *replay = graph.lane_step(graphs, model, host, state, _OPTIONS)
    assert list(graphs) == [batch.capacity]
    torch.testing.assert_close(replay, values, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close((actual.hidden, actual.cell), (expected.hidden, expected.cell))


def test_delay_phase_uses_only_current_clock():
    from native_runner.match_factory import NATIVE_GAMEPLAY_END_TICK
    from native_runner.training.v4.model import UniversalCardPolicyV4

    model = _lane_model()
    phase = UniversalCardPolicyV4(
        model.catalog,
        ability_catalog=model.ability_catalog,
        entity_archetype_catalog=model.entity_archetype_catalog,
        effect_catalog=model.effect_catalog,
        mechanic_profile_catalog=model.mechanic_profile_catalog,
        config=replace(model.config, delay_phase=True),
    )
    ticks = torch.arange(0, NATIVE_GAMEPLAY_END_TICK + 1, model.config.decision_ticks)
    times = (1 - ticks / NATIVE_GAMEPLAY_END_TICK).half()
    args = [torch.zeros(len(times), n) for n in (384, 128, 128)]
    with torch.no_grad():
        raw = phase._delay_offset_logits(*args, times)
        phase.delay_phase_bias[1, 2] = 0.25
        actual = phase._delay_offset_logits(*args, times) - raw
        expected = torch.zeros_like(actual)
        expected[1::2, 2] = 1
        torch.testing.assert_close(actual, expected)


def test_prepared_cache_rechecks_both_sources(monkeypatch, tmp_path):
    import json
    from hashlib import sha256

    policy, shard, seq = _example(monkeypatch)
    shard.path = tmp_path / "first.cril.zst"
    shard.path.write_bytes(b"original")
    shard.summary = {"compressed_sha256": sha256(shard.path.read_bytes()).hexdigest()}
    path = tmp_path / "first.json"
    path.write_text(json.dumps(shard.summary))
    cache = batches.LaneCache(0, 2**20)
    result = cache.prepare(path, shard, policy, [(seq, 8, None)], 4)
    row = cache.load(path)
    assert row.dropped == 4 and row.chunks[0][1:] == (8, None)
    assert cache.host_used == result[0][0].data.nbytes
    torch.testing.assert_close(row.chunks[0][0].views(), result[0][0].views())
    path.write_text("{}")
    with pytest.raises(ValueError, match="不一致"):
        cache.load(path)
    path.write_text(json.dumps(shard.summary))
    shard.path.write_bytes(b"new")
    with pytest.raises(ValueError, match="不一致"):
        cache.load(path)


def test_average_is_independent_of_save_boundaries(tmp_path):
    model = torch.nn.Linear(3, 2)
    avg = tr._EpochAverage(model, None, 0)
    snapshots = []
    for index in range(4):
        with torch.no_grad():
            model.weight.fill_(index**2)
            model.bias.fill_(index + 1)
        snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        avg.update()
        # 更新平均权重不能改变后续训练使用的参数。
        torch.testing.assert_close(model.state_dict(), snapshots[-1])
        if index == 1:
            torch.save(avg.state_dict(), tmp_path / "weights.pt")
            saved = torch.load(tmp_path / "weights.pt", weights_only=True)
            with pytest.raises(ValueError, match="进度"):
                tr._EpochAverage(model, saved, 1)
            with pytest.raises(ValueError, match="进度"):
                tr._EpochAverage(model, None, 2)
            with pytest.raises(ValueError, match="格式"):
                tr._EpochAverage(torch.nn.Linear(4, 3), saved, 2)
            avg = tr._EpochAverage(model, saved, 2)
    avg.apply()
    assert avg.count == 4
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, torch.stack([s[key] for s in snapshots]).mean(0))


def test_pre_phase_checkpoint_preserves_strict_loading_and_critic_upgrade(tmp_path):
    from native_runner.training.v4.checkpoint import load_actor_critic_checkpoint, save_actor_critic_checkpoint
    from native_runner.training.v4.model import UniversalCardPolicyV4

    original = _lane_model(anticipation=True)
    path = tmp_path / "old.pt"
    save_actor_critic_checkpoint(path, original, training_stage="imitation", gamma_per_decision=0.99)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    del payload["contract"]["model_config"]["delay_phase"]

    def make_model(**overrides):
        return UniversalCardPolicyV4(
            original.catalog,
            ability_catalog=original.ability_catalog,
            entity_archetype_catalog=original.entity_archetype_catalog,
            effect_catalog=original.effect_catalog,
            mechanic_profile_catalog=original.mechanic_profile_catalog,
            config=replace(original.config, **overrides),
        )

    for upgraded in (False, True):
        loaded = make_model(critic_privileged=upgraded)
        load_actor_critic_checkpoint(path, loaded, payload=payload)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value)
        with pytest.raises(ValueError, match="contract"):
            load_actor_critic_checkpoint(
                path, make_model(critic_privileged=upgraded, delay_phase=True), payload=payload
            )
    payload["contract"]["catalog_ids"]["card"] = "mismatched"
    with pytest.raises(ValueError, match="contract"):
        load_actor_critic_checkpoint(path, make_model(critic_privileged=True), payload=payload)


def test_larger_than_bucket_keeps_full_batch(monkeypatch):
    model, _, seq = _example(monkeypatch)
    monkeypatch.setattr(batches, "BUCKETS", (batches.Capacity(1, 1, 1, 1, 1),))
    batch = batches.prepare_batch(model, seq)
    assert batch.capacity.frames == seq.time_steps * seq.batch_size
    for key in ("gate", "gate_loss_mask", "value_loss_mask", "returns"):
        source = seq.actions.flat.gate if key == "gate" else getattr(seq, key).flatten()
        torch.testing.assert_close(batch.inputs()[key], source)
    assert batch.capacity.acts == int(seq.actions.flat.gate.sum())


def test_budget_zero_does_not_retain_batches(monkeypatch, tmp_path):
    policy, shard, seq = _example(monkeypatch)
    cache = batches.LaneCache(0, 0)
    assert cache.prepare(tmp_path / "shard.json", shard, policy, [(seq, 8, None)], 0)
    assert not cache.entries and cache.used == cache.host_used == 0
