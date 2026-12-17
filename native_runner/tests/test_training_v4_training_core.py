from dataclasses import fields, replace
from pathlib import Path
from threading import Event

import pytest
import torch

from native_runner.tests.test_training_v4_model import _batch, _model
from native_runner.tests.test_training_v4_padding import _assert_identical, _effects
from native_runner.tests.test_training_v4_ppo_expert_bc import _one_action, _wait_actions
from native_runner.training.v4 import training_core
from native_runner.training.v4.distributed_ppo import _ppo_objective, distributed_ppo_update_v4
from native_runner.training.v4.imitation import ILLossWeightsV4, ILSequenceV4, imitation_loss
from native_runner.training.v4.learning import discounted_returns, evaluate_recurrent_sequence, generalized_advantage_estimate
from native_runner.training.v4.ppo import PPOConfigV4, StoredRolloutV4
from native_runner.training.v4.tensors import concatenate_padded_tensor_records
from native_runner.training.v4 import train_imitation_cache
from native_runner.training.v4.train_imitation_cache import ReplayUnitV1, ShardTrainingPlanV1


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="当前环境无 CUDA 设备")),
])
def device(request):
    return torch.device(request.param)


@pytest.fixture
def use_backend():
    previous = training_core.training_ops
    try:
        yield training_core.configure_training_core
    finally:
        training_core.training_ops = previous


@pytest.mark.filterwarnings("error:RNN module weights are not part")
def test_shared_lstm_weights_preserve_checkpoint_and_gradients(device):
    torch.manual_seed(79)
    cell = _model().lstm_core.to(device)
    legacy = torch.nn.LSTMCell(cell.input_size, cell.hidden_size).to(device)
    cell.load_state_dict(legacy.state_dict(), strict=True)
    weights = cell.sequence_weights()
    assert tuple(map(id, weights)) == tuple(map(id, cell.parameters()))
    if device.type == "cuda" and torch.backends.cudnn.is_acceptable(cell.weight_ih):
        assert len({p.untyped_storage().data_ptr() for p in weights}) == 1
    addresses = [p.data_ptr() for p in weights]
    cell.to(device)
    assert [p.data_ptr() for p in cell.parameters()] == addresses

    x = torch.randn(5, 2, cell.input_size, device=device)
    h = torch.randn(1, 2, cell.hidden_size, device=device)
    c = torch.randn_like(h)
    y, hn, cn = torch._VF.lstm(x, (h, c), weights, True, 1, 0.0, True, False, False)
    # 单步与融合内核的浮点运算顺序不同，分别使用同一内核对照。
    state = (h[0], c[0])
    torch.testing.assert_close(cell(x[0], state), legacy(x[0], state), rtol=0, atol=0)
    reference = torch.nn.LSTM(cell.input_size, cell.hidden_size).to(device)
    reference.load_state_dict({f"{k}_l0": v for k, v in legacy.state_dict().items()})
    expected, (ref_h, ref_c) = reference(x, (h, c))
    torch.testing.assert_close((y, hn, cn), (expected, ref_h, ref_c), rtol=0, atol=0)
    actual_grad = torch.autograd.grad(y.sum() + cn.sum(), weights)
    expected_grad = torch.autograd.grad(expected.sum() + ref_c.sum(), tuple(reference.parameters()))
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    legacy.load_state_dict(cell.cpu().state_dict(), strict=True)


def test_returns_and_gae_preserve_episode_boundaries_and_gradients(device, use_backend):
    def run(backend):
        use_backend(backend)
        reward = torch.arange(1, 9, device=device, dtype=torch.float64).reshape(2, 4).T.requires_grad_()
        terminated = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 1]], dtype=torch.bool, device=device)
        truncated = torch.tensor([[0, 0], [0, 0], [1, 0], [0, 0]], dtype=torch.bool, device=device)
        next_value = torch.full_like(reward, 5.0, requires_grad=True)
        returns = discounted_returns(
            reward, terminated, truncated, gamma=0.75, truncation_bootstrap_value=next_value,
        )
        advantage, targets = generalized_advantage_estimate(
            reward, reward / 2, next_value, terminated, truncated, gamma=0.75, gae_lambda=0.8,
        )
        gradients = torch.autograd.grad((returns + advantage + targets).sum(), (reward, next_value))
        return returns, advantage, targets, gradients

    expected = run("python")
    actual = run("cpp")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0][1, 0].item() == 2.0
    assert actual[0][2, 0].item() == 6.75


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_cpu_scans_match_exactly_with_resets_and_empty_sequences(dtype, use_backend):
    generator = torch.Generator().manual_seed(27)
    rewards, values, bootstrap = [torch.randn(17, 6, generator=generator, dtype=dtype) for _ in range(3)]
    terminated = torch.rand(17, 6, generator=generator) < 0.15
    truncated = (torch.rand(17, 6, generator=generator) < 0.15) & ~terminated

    def run(backend, length):
        use_backend(backend)
        target = discounted_returns(
            rewards[:length], terminated[:length], truncated[:length], gamma=0.9997,
            truncation_bootstrap_value=bootstrap[:length],
        )
        advantage = generalized_advantage_estimate(
            rewards[:length], values[:length], bootstrap[:length], terminated[:length], truncated[:length],
            gamma=0.9997, gae_lambda=0.95,
        )
        return target, advantage

    for length in (0, 1, 17):
        torch.testing.assert_close(run("cpp", length), run("python", length), rtol=0, atol=0)


@pytest.mark.parametrize("all_wait", [False, True])
def test_imitation_core_matches_loss_and_parameter_gradients(device, use_backend, all_wait):
    torch.manual_seed(14)
    model = _model().to(device)
    batch = _batch()
    selected = _wait_actions(2) if all_wait else _one_action(2)
    sequence = ILSequenceV4(
        (batch, batch, batch),
        (selected, _wait_actions(2), selected),
        torch.tensor([[True, False], [False, False], [True, False]]),
        torch.tensor([[True, True], [True, True], [True, False]]),
        torch.tensor([[0.1, 0.2], [1.3, -0.2], [2.2, 0.0]]),
        gate_loss_mask=torch.tensor([[True, False], [True, True], [True, False]]),
        value_loss_mask=torch.tensor([[True, False], [True, False], [True, False]]),
    ).to(device)
    state = model.initial_state(2, device=device)
    state.hidden.fill_(0.3)
    state.cell.fill_(-0.2)

    def run(backend):
        use_backend(backend)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            evaluation = evaluate_recurrent_sequence(
                model, sequence.observations, sequence.actions, sequence.episode_start,
                initial_state=state, preencode_observations=True, batch_imitation_actions=True,
            )
            weights = ILLossWeightsV4(gate=0.75, delay=0.5, value=1.5)
            huber = imitation_loss(sequence, evaluation, weights=weights)
            mse = imitation_loss(sequence, evaluation, weights=weights, value_loss="mse")
        (huber.total + mse.total).backward()
        gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        metrics = [tuple(getattr(loss, item.name).detach() for item in fields(loss)) for loss in (huber, mse)]
        return metrics, gradients, evaluation.final_state.hidden.detach(), evaluation.final_state.cell.detach()

    expected = run("python")
    actual = run("cpp")
    if device.type == "cpu":
        torch.testing.assert_close(actual, expected)
        return
    # 批量矩阵乘与逐步矩阵乘的 BF16 反向累加顺序不同。
    expected_metrics, expected_gradients, expected_hidden, expected_cell = expected
    metrics, gradients, hidden, cell = actual
    torch.testing.assert_close(metrics, expected_metrics, rtol=0.01, atol=0.002)
    torch.testing.assert_close((hidden, cell), (expected_hidden, expected_cell), rtol=0.01, atol=0.002)
    assert gradients.keys() == expected_gradients.keys()
    expected_vector = torch.cat([expected_gradients[name].flatten() for name in gradients])
    actual_vector = torch.cat([value.flatten() for value in gradients.values()])
    assert (actual_vector - expected_vector).norm() / expected_vector.norm() < 0.015


def test_native_lane_selection_preserves_canonical_padding(device, use_backend):
    first = _effects(0).to(device)
    second = _effects(2).to(device)
    inputs = (
        concatenate_padded_tensor_records((first, first)),
        concatenate_padded_tensor_records((second, second)),
    )
    indices = torch.tensor([1, 0, 1])
    use_backend("python")
    expected = concatenate_padded_tensor_records(inputs, indices=indices)
    use_backend("cpp")
    actual = concatenate_padded_tensor_records(inputs, indices=indices)
    _assert_identical(actual, expected)
    assert actual.parent_index[:3].tolist() == [[-1, -1]] * 3


def test_native_cpu_lane_selection_checks_indices_and_preserves_autograd(use_backend):
    use_backend("cpp")
    pack = training_core.training_ops.concatenate_padded
    values = torch.arange(12, dtype=torch.float32).reshape(4, 3)[1:]
    indices = torch.tensor([2, 0, 2])
    expected = torch.cat((values[indices], (values + 1)[indices]))
    torch.testing.assert_close(pack((values, values + 1), indices, 0), expected, rtol=0, atol=0)
    with pytest.raises(IndexError, match="下标越界"):
        pack((values,), torch.tensor([-1]), 0)
    values.requires_grad_()
    result = pack((values, values + 1), indices, 0)
    (gradient,) = torch.autograd.grad(result.sum(), (values,))
    torch.testing.assert_close(gradient, torch.tensor([[2.0], [0.0], [4.0]]).expand_as(values))


@pytest.mark.parametrize("prefetch", [False, True])
def test_shard_prefetch_preserves_resume_order_and_dummy_rank(monkeypatch, prefetch):
    unit = ReplayUnitV1("回放", (0,), (1,))
    plans = [ShardTrainingPlanV1(Path(str(index)), (unit,)) for index in range(5)]
    groups = ((plans[0], plans[1]), (plans[2], plans[3]), (plans[4],))
    calls = []
    started = Event()

    def load(paths, *, workers):
        calls.extend(paths)
        if paths == [plans[0].summary_path]:
            started.set()
        return tuple(paths)

    monkeypatch.setattr(train_imitation_cache, "load_il_cache_shards", load)
    iterator = train_imitation_cache._iter_loaded_groups(
        groups, first_group=1, rank=1, shards_per_rank=1,
        dummy_plan=plans[0], load_workers=1, prefetch=prefetch,
    )
    first = next(iterator)
    assert first[:5] == (1, groups[1], (plans[3],), False, (plans[3].summary_path,))
    if prefetch:
        assert started.wait(timeout=5)
    else:
        assert not started.is_set()
    second = next(iterator)
    assert second[:5] == (2, groups[2], (plans[0],), True, (plans[0].summary_path,))
    assert list(iterator) == []
    assert calls == [plans[3].summary_path, plans[0].summary_path]


@pytest.mark.parametrize("extra_padding", [0, 2])
def test_ppo_core_matches_chunked_training_update(device, use_backend, extra_padding):
    torch.manual_seed(18)
    initial = _model()
    reference = _model().to(device).eval()
    batch = _batch()
    rollout = StoredRolloutV4(
        observations=(batch, batch, batch),
        actions=(_one_action(2), _wait_actions(2), _wait_actions(2)),
        episode_start=torch.tensor([[True, True], [False, False], [False, False]]),
        valid_mask=torch.tensor([[True, True], [True, False], [True, False]]),
        behavior_log_prob=torch.tensor([[-2.1, -0.4], [-0.1, 0.0], [-0.1, 0.0]]),
        behavior_value=torch.tensor([[0.1, -0.2], [-0.1, 0.0], [0.3, 0.0]]),
        next_value=torch.tensor([[-0.1, 0.2], [0.3, 0.0], [0.0, 0.0]]),
        rewards=torch.tensor([[0.0, -1.0], [0.2, 0.0], [1.0, 0.0]]),
        terminated=torch.tensor([[False, True], [False, False], [True, False]]),
        truncated=torch.zeros(3, 2, dtype=torch.bool),
        initial_state=initial.initial_state(2),
        gate_temperature=1.0,
        action_temperature=1.0,
        continue_temperature=1.0,
        policy_state_id="training-core-parity",
        episode_result=torch.tensor([1.0, -1.0]),
        episode_win=torch.tensor([True, False]),
    )
    config = PPOConfigV4(kl_reference_coefficient=0.1, upgo=0.3)
    if extra_padding:
        rollout = replace(
            rollout,
            observations=rollout.observations + (batch,) * extra_padding,
            actions=rollout.actions + (_wait_actions(2),) * extra_padding,
            **{
                name: torch.nn.functional.pad(getattr(rollout, name), (0, 0, 0, extra_padding))
                for name in (
                    "episode_start", "valid_mask", "behavior_log_prob", "behavior_value",
                    "next_value", "rewards", "terminated", "truncated",
                )
            },
        )

    def run(backend):
        use_backend(backend)
        model = _model().to(device)
        model.load_state_dict(initial.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
        metrics = distributed_ppo_update_v4(
            model, optimizer, rollout, epochs=1, lane_minibatch_size=2, sequence_chunk_steps=2,
            config=config, reference_model=reference,
            autocast_dtype=torch.bfloat16 if device.type == "cuda" and not extra_padding else None,
        )
        measurements = {name: value for name, value in metrics[0].items() if not name.endswith("_seconds")}
        return model.state_dict(), optimizer.state_dict(), measurements

    expected_model, expected_optimizer, expected_metrics = run("python")
    model, optimizer, metrics = run("cpp")
    if extra_padding:
        assert metrics.pop("evaluated_frame_count") == expected_metrics.pop("evaluated_frame_count") - 1
        assert metrics.pop("evaluated_frame_fraction") < expected_metrics.pop("evaluated_frame_fraction")
    assert metrics == pytest.approx(expected_metrics, rel=1e-5, abs=1e-6)
    if extra_padding and device.type == "cuda":
        # 跳过填充会改变 CUDA 矩阵形状，近零梯度经过 Adam 时可放大逐元素舍入差异。
        difference = torch.cat([(model[name] - expected_model[name]).flatten() for name in model])
        reference_update = torch.cat([
            (expected_model[name] - value.to(device)).flatten() for name, value in initial.state_dict().items()
        ])
        assert difference.norm() < 0.01 * reference_update.norm()
    else:
        torch.testing.assert_close(model, expected_model)
    torch.testing.assert_close(optimizer, expected_optimizer)


def test_ppo_mixed_precision_win_head_and_metric_counts(device, use_backend):
    shape = (17, 19)
    valid = torch.ones(shape, device=device, dtype=torch.bool)
    config = PPOConfigV4(value_clip_range=None, entropy_coefficient=0.0)

    def run(backend):
        use_backend(backend)
        log_prob = torch.full(shape, -0.25, device=device, dtype=torch.bfloat16, requires_grad=True)
        win_logits = torch.full_like(log_prob, 0.5, requires_grad=True)
        zeros = torch.zeros_like(log_prob)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, policy_sum, metrics = _ppo_objective(
                log_prob, zeros, zeros, zeros, torch.ones_like(log_prob), zeros, valid,
                old_value=None, win_logits=win_logits, episode_result=valid[0], ref_log_prob=None,
                config=config, kl_reference=0.0,
            )
        gradients = torch.autograd.grad(loss, (log_prob, win_logits))
        return loss.detach(), policy_sum, metrics, gradients

    expected = run("python")
    actual = run("cpp")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[-1][1].abs().sum().item() > 0


@pytest.mark.parametrize("interval", [False, True])
def test_live_cpp_gate_losses_and_gradients(device, use_backend, interval):
    from native_runner.training.v4 import train_live_offline_rl as live

    torch.manual_seed(17)
    logits = torch.randn(5, 2, device=device, requires_grad=True)
    anchor = torch.randn_like(logits).log_softmax(-1)
    returns = torch.randn(5, device=device)
    predictions = torch.randn(3, 5, device=device)
    data = dict(
        gates=torch.tensor([1, 0, -1, 1, 0], device=device),
        gate_weight=returns.new_tensor([1., 1., 0., 2., 3.]),
        act_weight=returns.new_tensor([1., 0., 0., 2., 0.]),
        wait_weight=returns.new_tensor([0., 1., 0., 0., 3.]),
        kl_weight=torch.ones_like(returns),
        interval_weight=returns.new_tensor([1., 2.] if interval else []),
        interval_ids=torch.tensor([0, 0, 1], device=device),
        interval_steps=returns.new_tensor([2., 1., 3.]),
        interval_rows=torch.tensor([1, 2, 4], device=device),
    )

    def run(backend):
        use_backend(backend)
        adv = live.conservative_weights(returns, predictions, 0.7, 0.3)
        losses = live.gate_losses(logits.log_softmax(-1), data, anchor, adv, 0.4)
        gradients = [torch.autograd.grad(losses[k], logits, retain_graph=True)[0].flatten()
                     for k in ("act_weighted", "wait_weighted", "policy_kl")]
        a, b, penalty = gradients
        if backend == "cpp":
            update = training_core.training_ops.projected_update(a, b, penalty, 0.3, 0.15, 0.01)
        else:
            a, b = live.project_gate_gradients(a, b)
            direction = 0.3 * a + 0.7 * b + 0.15 * penalty
            update = direction * (0.01 / direction.norm().clamp_min(1.))
        return adv, losses, gradients, update

    torch.testing.assert_close(run("cpp"), run("python"), atol=0, rtol=0)


def test_auxiliary_cpp_losses_and_gradients(device, use_backend):
    from native_runner.training.v4.forecast import anticipation_loss
    from native_runner.training.v4.opponent import OpponentTargets, opponent_losses

    torch.manual_seed(71)
    logits = torch.randn(3, 65, device=device, requires_grad=True)
    future = torch.tensor([[0, 3, 3], [-1, -1, -1], [0, 0, 4]], device=device)
    targets = OpponentTargets(
        logits.new_tensor([2., -1., 7.]), torch.tensor([[3, 4], [-1, -1], [5, 3]], device=device),
        torch.tensor([[1, 0], [-1, -1], [4, 2]], device=device), future,
    )

    def run(backend):
        use_backend(backend)
        opponent = opponent_losses(logits, targets)
        aux = anticipation_loss(logits[:, :24], future)
        return opponent, aux, torch.autograd.grad(opponent.mean() + aux, logits)

    torch.testing.assert_close(run("cpp"), run("python"), rtol=0, atol=0)
