"""Synchronous multi-GPU PPO updates for recurrent rollout segments."""

from __future__ import annotations

import math
import time
from typing import Sequence, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn

from . import training_core
from .model import UniversalCardPolicyV4
from .ppo import PPOConfigV4, StoredRolloutV4
from .tensors import (
    ActionSequenceV4,
    CardSetV4,
    UniversalSemanticBatchV4,
    concatenate_padded_tensor_records,
    concatenate_tensor_records,
)


def _world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _sum(value: Tensor) -> Tensor:
    _rank, world_size = _world()
    if world_size > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def _allreduce_gradients(parameters: Sequence[nn.Parameter], *, world_size: int) -> None:
    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not trainable:
        raise ValueError("distributed PPO has no trainable parameters")
    gradients = [
        (
            parameter.grad
            if parameter.grad is not None
            else torch.zeros_like(parameter, memory_format=torch.preserve_format)
        )
        for parameter in trainable
    ]
    if world_size > 1:
        flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        offset = 0
        for parameter, gradient in zip(trainable, gradients, strict=True):
            count = parameter.numel()
            reduced = flat[offset : offset + count].view_as(parameter)
            if parameter.grad is None:
                parameter.grad = reduced.clone()
            else:
                parameter.grad.copy_(reduced)
            offset += count
    else:
        for parameter, gradient in zip(trainable, gradients, strict=True):
            if parameter.grad is None:
                parameter.grad = gradient


def _global_normalize_advantages(advantages: Tensor, valid_mask: Tensor, *, device: torch.device) -> Tensor:
    selected = advantages[valid_mask].to(device=device, dtype=torch.float64)
    statistics = torch.tensor(
        [
            float(selected.sum()) if selected.numel() else 0.0,
            float(selected.square().sum()) if selected.numel() else 0.0,
            float(selected.numel()),
        ],
        dtype=torch.float64,
        device=device,
    )
    _sum(statistics)
    count = statistics[2]
    if float(count) <= 1.0:
        return advantages
    mean = statistics[0] / count
    variance = (statistics[1] / count - mean.square()).clamp_min(0.0)
    return (advantages - mean.cpu().to(advantages.dtype)) / (variance.sqrt().cpu().to(advantages.dtype) + 1e-8)


def _global_rollout_statistics(
    rollout: StoredRolloutV4, advantages: Tensor, returns: Tensor, *, device: torch.device
) -> dict[str, float]:
    valid = rollout.valid_mask
    reward = rollout.rewards[valid].double()
    advantage = advantages[valid].double()
    target_return = returns[valid].double()
    behavior_value = rollout.behavior_value[valid].double()
    error = behavior_value - target_return

    def moments(value: Tensor) -> tuple[float, float]:
        return float(value.sum()), float(value.square().sum())

    reward_sum, reward_square_sum = moments(reward)
    advantage_sum, advantage_square_sum = moments(advantage)
    return_sum, return_square_sum = moments(target_return)
    value_sum, _value_square_sum = moments(behavior_value)
    error_sum, error_square_sum = moments(error)
    statistics = torch.tensor(
        [
            float(valid.sum()),
            reward_sum,
            reward_square_sum,
            advantage_sum,
            advantage_square_sum,
            return_sum,
            return_square_sum,
            value_sum,
            error_sum,
            error_square_sum,
        ],
        dtype=torch.float64,
        device=device,
    )
    _sum(statistics)
    count = max(float(statistics[0]), 1.0)

    def mean_std(total: Tensor, square_total: Tensor) -> tuple[float, float]:
        mean = total / count
        variance = (square_total / count - mean.square()).clamp_min(0.0)
        return float(mean), float(variance.sqrt())

    reward_mean, reward_std = mean_std(statistics[1], statistics[2])
    advantage_mean, advantage_std = mean_std(statistics[3], statistics[4])
    return_mean, return_std = mean_std(statistics[5], statistics[6])
    error_mean = statistics[8] / count
    error_variance = (statistics[9] / count - error_mean.square()).clamp_min(0.0)
    return_variance = statistics[6] / count - (statistics[5] / count).square()
    explained_variance = 1.0 - float(error_variance / return_variance) if float(return_variance) > 1e-12 else 0.0
    return {
        "reward_mean": reward_mean,
        "reward_std": reward_std,
        "return_mean": return_mean,
        "return_std": return_std,
        "advantage_mean": advantage_mean,
        "advantage_std": advantage_std,
        "behavior_value_mean": float(statistics[7] / count),
        "value_explained_variance": explained_variance,
    }


def _check_temperatures(model: UniversalCardPolicyV4, rollout: StoredRolloutV4) -> None:
    for actual, expected, label in (
        (model.ppo_gate_temperature, rollout.gate_temperature, "gate"),
        (model.ppo_action_temperature, rollout.action_temperature, "action"),
        (model.ppo_continue_temperature, rollout.continue_temperature, "continue"),
        (model.ppo_action_mix, rollout.action_mix, "action_mix"),
    ):
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"distributed PPO {label} temperature changed")


def _balanced_lane_permutation(
    lane_lengths: Sequence[int], *, minibatch_size: int, generator: torch.Generator,
) -> Tensor:
    """Shuffle lanes while balancing valid-frame work across minibatches."""

    batch_size = len(lane_lengths)
    if batch_size <= 0 or minibatch_size <= 0:
        raise ValueError("PPO lane balancing requires positive batch sizes")
    batch_count = math.ceil(batch_size / minibatch_size)
    random_order = torch.randperm(batch_size, generator=generator).tolist()
    longest_first = sorted(random_order, key=lambda lane: -int(lane_lengths[lane]))
    capacities = [min(minibatch_size, batch_size - index * minibatch_size) for index in range(batch_count)]
    bins: list[list[int]] = [[] for _ in capacities]
    loads = [0 for _ in capacities]
    for lane in longest_first:
        available = [index for index, capacity in enumerate(capacities) if len(bins[index]) < capacity]
        target = min(available, key=lambda index: (loads[index], index))
        bins[target].append(lane)
        loads[target] += int(lane_lengths[lane])
    return torch.tensor([lane for batch in bins for lane in batch], dtype=torch.long)


def _ppo_objective(
    log_prob: Tensor,
    entropy: Tensor,
    value: Tensor,
    old_log_prob: Tensor,
    advantage: Tensor,
    target_return: Tensor,
    valid: Tensor,
    *,
    old_value: Tensor | None,
    win_logits: Tensor | None,
    episode_result: Tensor | None,
    ref_log_prob: Tensor | None,
    config: PPOConfigV4,
    kl_reference: float,
) -> tuple[Tensor, Tensor, Tensor]:
    if training_core.training_ops is not None:
        return training_core.training_ops.ppo_objective(
            log_prob, entropy, value, old_log_prob, advantage, target_return, valid, old_value,
            win_logits, episode_result, ref_log_prob, config.clip_range, config.value_clip_range or 0.0,
            config.value_coefficient, config.entropy_coefficient, config.win_value_coefficient, kl_reference,
        )

    log_ratio = log_prob - old_log_prob
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - config.clip_range, 1.0 + config.clip_range) * advantage
    policy_values = -torch.minimum(unclipped, clipped)

    raw_value = (value - target_return).square()
    if old_value is not None:
        value_clip_range = config.value_clip_range
        assert value_clip_range is not None
        clipped_value = old_value + (value - old_value).clamp(-value_clip_range, value_clip_range)
        raw_value = torch.maximum(raw_value, (clipped_value - target_return).square())

    weight = valid.to(log_prob.dtype)
    policy_sum = (policy_values * weight).sum()
    value_sum = 0.5 * (raw_value * weight).sum()
    entropy_sum = (entropy * weight).sum()
    loss_sum = policy_sum + config.value_coefficient * value_sum
    win_sum = torch.zeros((), device=log_prob.device, dtype=torch.float64)
    if win_logits is not None and episode_result is not None:
        win_target = (episode_result > 0).to(device=win_logits.device, dtype=win_logits.dtype)
        win_target = win_target.unsqueeze(0).expand_as(win_logits)
        win_sum = (
            torch.nn.functional.binary_cross_entropy_with_logits(win_logits, win_target, reduction="none")
            * weight
        ).sum().to(torch.float64)
        loss_sum = loss_sum + config.win_value_coefficient * win_sum.to(loss_sum.dtype)
    if config.entropy_coefficient:
        loss_sum = loss_sum - config.entropy_coefficient * entropy_sum
    kl_sum = torch.zeros_like(win_sum)
    if ref_log_prob is not None:
        kl_sum = ((log_prob - ref_log_prob.to(log_prob.dtype)) * weight).sum().to(torch.float64)
        loss_sum = loss_sum + kl_reference * kl_sum.to(loss_sum.dtype)

    # 指标仍按原始张量精度统计，保持 target_kl 提前停止条件的口径。
    with torch.no_grad(), torch.autocast(device_type=log_prob.device.type, enabled=False):
        metrics = torch.stack(
            (
                policy_sum.detach().double(),
                value_sum.detach().double(),
                entropy_sum.detach().double(),
                ((-log_ratio) * weight).sum().double(),
                (((ratio - 1.0).abs() > config.clip_range).to(weight.dtype) * weight).sum().double(),
                weight.sum().double(),
                win_sum.detach(),
                kl_sum.detach(),
            )
        )
    return loss_sum, policy_sum.detach(), metrics


def distributed_ppo_update_v4(
    model: UniversalCardPolicyV4,
    optimizer: torch.optim.Optimizer,
    rollout: StoredRolloutV4,
    *,
    epochs: int,
    lane_minibatch_size: int,
    lane_microbatch_size: int | None = None,
    sequence_chunk_steps: int,
    config: PPOConfigV4 | None = None,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
    expected_policy_state_id: str | None = None,
    reference_model: UniversalCardPolicyV4 | None = None,
    validate: bool = False,
) -> list[dict[str, float]]:
    """Train synchronously across ranks with chunked recurrent backpropagation.

    Every rank owns a disjoint rollout shard. Gradients are weighted by the
    global valid-frame count before one all-reduce, so uneven terminal lengths
    and a one-lane shard imbalance do not bias the update. Model parameters are
    fixed while all time chunks of a minibatch are evaluated; hidden state is
    carried forward and detached only at chunk boundaries (ordinary TBPTT).
    """

    rollout.validate()
    if rollout.time_steps > 1 and torch.any(rollout.episode_start[1:]):
        raise ValueError("distributed PPO lanes must contain one episode each")
    if rollout.time_steps > 1 and torch.any(rollout.valid_mask[1:] & ~rollout.valid_mask[:-1]):
        raise ValueError("distributed PPO lane validity must be one contiguous prefix")
    if expected_policy_state_id is not None and (rollout.policy_state_id != expected_policy_state_id):
        raise ValueError("distributed PPO rollout behavior identity differs")
    actual_microbatch_size = lane_minibatch_size if lane_microbatch_size is None else int(lane_microbatch_size)
    if (
        epochs <= 0
        or lane_minibatch_size <= 0
        or actual_microbatch_size <= 0
        or actual_microbatch_size > lane_minibatch_size
        or sequence_chunk_steps <= 0
    ):
        raise ValueError("distributed PPO batch settings must be positive")
    _check_temperatures(model, rollout)
    actual = config or PPOConfigV4()
    # daybreak KL 锚点：kl_coef·KL(learner‖reference)——采样估计
    # E_{a~π_l}[logπ_l(a)−logπ_r(a)] 对 KL 无偏；参考模型与 learner
    # 用同一温度/混合打分（冻结 no_grad，不更新）。
    kl_reference = (
        float(actual.kl_reference_coefficient) if reference_model is not None else 0.0
    )
    if reference_model is not None and kl_reference <= 0.0:
        reference_model = None
    rank, world_size = _world()
    device = next(model.parameters()).device
    non_blocking = device.type == "cuda"
    advantages, returns = rollout.advantages_and_returns(
        gamma=actual.gamma, gae_lambda=actual.gae_lambda,
        outcome_gamma=actual.outcome_gamma, upgo=actual.upgo,
    )
    rollout_statistics = _global_rollout_statistics(rollout, advantages, returns, device=device)
    advantages = _global_normalize_advantages(advantages, rollout.valid_mask, device=device)
    lane_lengths = rollout.valid_mask.sum(dim=0).cpu()
    lengths = lane_lengths.tolist()
    trim_padding = training_core.training_ops is not None and not validate

    global_batches = math.ceil(rollout.batch_size / lane_minibatch_size)
    if world_size > 1:
        batch_count = torch.tensor(global_batches, device=device, dtype=torch.long)
        dist.all_reduce(batch_count, op=dist.ReduceOp.MAX)
        global_batches = int(batch_count)
    parameters = tuple(model.parameters())
    metrics: list[dict[str, float]] = []
    stop_for_kl = False

    for epoch in range(epochs):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0x51F0_0000 + epoch * 4099 + rank)
        permutation = _balanced_lane_permutation(lengths, minibatch_size=lane_minibatch_size, generator=generator)
        for minibatch in range(global_batches):
            start_lane = minibatch * lane_minibatch_size
            indices = permutation[start_lane : start_lane + lane_minibatch_size]
            has_local_data = bool(indices.numel())
            local_valid = sum(lengths[index] for index in indices.tolist())
            global_valid = torch.tensor(local_valid, device=device, dtype=torch.float64)
            _sum(global_valid)
            if (int(global_valid) if world_size > 1 else local_valid) <= 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(16, device=device, dtype=torch.float64)
            evaluated_frames = 0
            dense_frames = 0
            selection_seconds = 0.0
            assembly_seconds = 0.0
            gradient_sync_seconds = 0.0
            optimizer_step_seconds = 0.0
            forward_backward_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            forward_backward_seconds = 0.0
            if has_local_data:
                for microbatch_start in range(0, int(indices.numel()), actual_microbatch_size):
                    selection_started = time.perf_counter()
                    microbatch_indices = indices[microbatch_start : microbatch_start + actual_microbatch_size]
                    lane_indices = None if int(microbatch_indices.numel()) == rollout.batch_size else microbatch_indices

                    def select_time(value: Tensor) -> Tensor:
                        if lane_indices is None:
                            return value
                        return value.index_select(1, lane_indices.to(value.device))

                    selected_batch_size = int(microbatch_indices.numel())
                    selected_valid_mask = select_time(rollout.valid_mask)
                    selected_episode_start = select_time(rollout.episode_start)
                    selected_behavior_log_prob = select_time(rollout.behavior_log_prob)
                    selected_behavior_value = select_time(rollout.behavior_value)
                    selected_forced_gate = (
                        torch.zeros_like(selected_valid_mask)
                        if rollout.forced_gate_mask is None
                        else select_time(rollout.forced_gate_mask)
                    )
                    selected_initial_state = (
                        rollout.initial_state
                        if lane_indices is None
                        else rollout.initial_state.index_select(lane_indices.to(rollout.initial_state.hidden.device))
                    )
                    selected_advantages = select_time(advantages)
                    selected_returns = select_time(returns)
                    state = selected_initial_state.to(device)
                    # KL 参考模型有自己的 recurrent 轨迹（权重不同，
                    # hidden 不能复用 learner 的）。
                    ref_state = (
                        selected_initial_state.to(device) if reference_model is not None else None
                    )
                    # daybreak labels_of: метки placement search текущего
                    # микробатча — глобальный row lane'а → позиция в выборке.
                    mb_pos: dict[int, int] | None = None
                    mb_labels: tuple = ()
                    if rollout.search_labels:
                        global_rows = (
                            microbatch_indices.tolist()
                            if lane_indices is not None
                            else range(rollout.batch_size)
                        )
                        mb_pos = {int(g): i for i, g in enumerate(global_rows)}
                        mb_labels = tuple(
                            e for e in rollout.search_labels if int(e["b"]) in mb_pos)
                    want_search = bool(mb_labels) and actual.search_coef > 0
                    selected_lengths = lane_lengths if lane_indices is None else lane_lengths.index_select(0, lane_indices)
                    # 有效帧是连续前缀。整批结束后的填充既不参与损失，也不会再提供循环状态。
                    horizon = int(selected_lengths.max()) if trim_padding and not want_search else rollout.time_steps
                    selection_seconds += time.perf_counter() - selection_started

                    for time_start in range(0, horizon, sequence_chunk_steps):
                        dense_end = min(rollout.time_steps, time_start + sequence_chunk_steps)
                        time_end = min(horizon, dense_end)
                        chunk_steps = time_end - time_start
                        active_lanes = (selected_lengths > time_start).nonzero(as_tuple=False).flatten()
                        if not active_lanes.numel():
                            break
                        all_lanes_active = int(active_lanes.numel()) == selected_batch_size
                        evaluated_frames += chunk_steps * int(active_lanes.numel())
                        dense_frames += (dense_end - time_start) * selected_batch_size
                        assembly_started = time.perf_counter()
                        source_lanes = None
                        if lane_indices is not None or not all_lanes_active:
                            source_lanes = (
                                active_lanes if lane_indices is None else lane_indices.index_select(0, active_lanes)
                            )
                        chunk_actions = rollout.actions[time_start:time_end]
                        if source_lanes is not None:
                            chunk_actions = tuple(
                                action.index_select(source_lanes.to(action.gate.device))
                                for action in chunk_actions
                            )
                        flat_observations = concatenate_padded_tensor_records(
                            rollout.observations[time_start:time_end], indices=source_lanes,
                        )
                        if not isinstance(flat_observations, UniversalSemanticBatchV4):
                            raise TypeError("PPO observation concatenation changed type")
                        flat_observations = flat_observations.to_model_input(device, non_blocking=non_blocking)
                        flat_priv = None
                        if rollout.critic_priv is not None:
                            chunk_priv = rollout.critic_priv[time_start:time_end]
                            if source_lanes is not None:
                                chunk_priv = tuple(
                                    item.index_select(source_lanes.to(item.mask.device))
                                    for item in chunk_priv
                                )
                            flat_priv = cast(
                                CardSetV4, concatenate_tensor_records(chunk_priv)
                            ).to(device, non_blocking=non_blocking)
                        flat_actions = concatenate_tensor_records(chunk_actions)
                        if not isinstance(flat_actions, ActionSequenceV4):
                            raise TypeError("PPO action concatenation changed type")
                        flat_actions = flat_actions.to(device, non_blocking=non_blocking)
                        active_lanes_device = (
                            active_lanes if all_lanes_active else active_lanes.to(device, non_blocking=non_blocking)
                        )

                        def select_chunk(value: Tensor) -> Tensor:
                            rows = value[time_start:time_end]
                            if all_lanes_active:
                                return rows
                            indices_on_device = (
                                active_lanes_device if rows.device == device else active_lanes.to(rows.device)
                            )
                            return rows.index_select(1, indices_on_device)

                        episode_start = select_chunk(selected_episode_start).to(device, non_blocking=non_blocking)
                        chunk_state = state if all_lanes_active else state.index_select(active_lanes_device)
                        conditioned_gate_mask = select_chunk(selected_forced_gate).to(device, non_blocking=non_blocking)
                        assembly_seconds += time.perf_counter() - assembly_started

                        cuda_start = None
                        cuda_end = None
                        cpu_forward_started = time.perf_counter()
                        if device.type == "cuda":
                            cuda_start = torch.cuda.Event(enable_timing=True)
                            cuda_end = torch.cuda.Event(enable_timing=True)
                            cuda_start.record()
                        with torch.autocast(
                            device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
                        ):
                            encoded_flat = model.encode_observation(flat_observations, validate=validate)
                            sequence_evaluation = model.evaluate_encoded_action_sequence(
                                flat_observations,
                                encoded_flat,
                                chunk_state,
                                flat_actions,
                                episode_start,
                                time_steps=chunk_steps,
                                gate_temperature=rollout.gate_temperature,
                                action_temperature=rollout.action_temperature,
                                continue_temperature=rollout.continue_temperature,
                                conditioned_gate_mask=conditioned_gate_mask,
                                action_mix=rollout.action_mix,
                                critic_priv=flat_priv,
                                return_target_log_probs=want_search,
                                validate=validate,
                            )
                            (evaluated_log_prob, evaluated_entropy, evaluated_value, final_state, evaluated_win) = (
                                sequence_evaluation[:5]
                            )
                            evaluated_target_log_probs = (
                                sequence_evaluation[5] if want_search else None
                            )
                            ref_log_prob = None
                            if reference_model is not None and ref_state is not None:
                                # 同温度/同混合打分参考策略——锚的是分布本身，
                                # 不是采样动作（ref 为旧 checkpoint，
                                # critic_privileged=False → 不喂 priv）。
                                ref_chunk_state = (
                                    ref_state if all_lanes_active else ref_state.index_select(active_lanes_device)
                                )
                                with torch.no_grad():
                                    ref_encoded = reference_model.encode_observation(
                                        flat_observations, validate=False)
                                    ref_eval = reference_model.evaluate_encoded_action_sequence(
                                        flat_observations,
                                        ref_encoded,
                                        ref_chunk_state,
                                        flat_actions,
                                        episode_start,
                                        time_steps=chunk_steps,
                                        gate_temperature=rollout.gate_temperature,
                                        action_temperature=rollout.action_temperature,
                                        continue_temperature=rollout.continue_temperature,
                                        conditioned_gate_mask=conditioned_gate_mask,
                                        action_mix=rollout.action_mix,
                                        validate=False,
                                    )
                                ref_log_prob = ref_eval[0]
                                ref_final = ref_eval[3]
                                if all_lanes_active:
                                    ref_state = ref_final
                                else:
                                    ref_state.hidden.index_copy_(0, active_lanes_device, ref_final.hidden)
                                    ref_state.cell.index_copy_(0, active_lanes_device, ref_final.cell)
                            valid = select_chunk(selected_valid_mask).to(device, non_blocking=non_blocking)
                            advantage = select_chunk(selected_advantages).to(
                                device=device, dtype=evaluated_log_prob.dtype, non_blocking=non_blocking,
                            )
                            old_log_prob = select_chunk(selected_behavior_log_prob).to(
                                device=device, dtype=evaluated_log_prob.dtype, non_blocking=non_blocking,
                            )
                            target_return = select_chunk(selected_returns).to(
                                device=device, dtype=evaluated_value.dtype, non_blocking=non_blocking,
                            )
                            old_value = None
                            if actual.value_clip_range is not None:
                                old_value = select_chunk(selected_behavior_value).to(
                                    device=device, dtype=evaluated_value.dtype, non_blocking=non_blocking,
                                )

                            selected_result = None
                            win_logits = None
                            if actual.win_value_coefficient and rollout.episode_result is not None:
                                # 终局胜负标签广播到该 lane 的每个有效决策。
                                selected_result = rollout.episode_result
                                if lane_indices is not None:
                                    selected_result = selected_result.index_select(
                                        0, lane_indices.to(selected_result.device)
                                    )
                                if not all_lanes_active:
                                    selected_result = selected_result.index_select(
                                        0, active_lanes.to(selected_result.device)
                                    )
                                win_logits = evaluated_win
                            loss_sum, policy_sum, objective_metrics = _ppo_objective(
                                evaluated_log_prob, evaluated_entropy, evaluated_value, old_log_prob, advantage,
                                target_return, valid, old_value=old_value, win_logits=win_logits,
                                episode_result=selected_result, ref_log_prob=ref_log_prob, config=actual,
                                kl_reference=kl_reference,
                            )
                            # daybreak search_loss: CE(softmax(scores/τ),
                            # whole-board logp по клеткам меток), вес = spread,
                            # метки со spread<=margin отбрасываются.
                            search_sum = torch.zeros((), device=device, dtype=torch.float64)
                            if want_search and evaluated_target_log_probs is not None:
                                chunk_labels = [
                                    e for e in mb_labels
                                    if time_start <= int(e["t"]) < time_end
                                ]
                                rows_l: list[int] = []
                                cells_l: list[tuple] = []
                                scores_l: list[tuple] = []
                                steps_l: list[int] = []
                                lane_count = int(active_lanes.numel())
                                for e in chunk_labels:
                                    mb = mb_pos.get(int(e["b"]))
                                    if mb is None:
                                        continue
                                    pos = (active_lanes == mb).nonzero(as_tuple=False)
                                    if pos.numel() == 0:
                                        continue
                                    rows_l.append(
                                        (int(e["t"]) - time_start) * lane_count
                                        + int(pos[0, 0]))
                                    cells_l.append(e["cells"])
                                    scores_l.append(e["scores"])
                                    steps_l.append(int(e["step"]))
                                if rows_l:
                                    k_max = max(len(c) for c in cells_l)
                                    cells_t = torch.tensor(
                                        [tuple(c) + (-1,) * (k_max - len(c)) for c in cells_l],
                                        dtype=torch.long, device=device)
                                    scores_t = torch.tensor(
                                        [tuple(float("nan") if s is None else float(s) for s in sc)
                                         + (float("nan"),) * (k_max - len(sc)) for sc in scores_l],
                                        dtype=torch.float32, device=device)
                                    row_t = torch.tensor(rows_l, dtype=torch.long, device=device)
                                    step_t = torch.tensor(steps_l, dtype=torch.long, device=device)
                                    flat_lp = evaluated_target_log_probs.flatten(0, 1)
                                    lp_rows = flat_lp.index_select(0, row_t)
                                    lp = lp_rows[
                                        torch.arange(lp_rows.shape[0], device=device), step_t]
                                    real = cells_t >= 0
                                    z = lp.gather(1, cells_t.clamp(min=0)).masked_fill(
                                        ~real, float("-inf"))
                                    score = scores_t.to(lp.dtype).masked_fill(~real, float("-inf"))
                                    spread = score.amax(1) - score.masked_fill(
                                        ~real, float("inf")).amin(1)
                                    use = spread > actual.search_margin
                                    if bool(use.any()):
                                        target = torch.softmax(score[use] / actual.search_tau, dim=1)
                                        ce = -(target * z[use].masked_fill(
                                            ~real[use], 0)).sum(1)
                                        w = spread[use] / spread[use].mean()
                                        search_term = (ce * w).mean()
                                        search_sum = search_term.to(torch.float64)
                                        loss_sum = loss_sum + actual.search_coef * search_term.to(
                                            loss_sum.dtype)
                                        with torch.no_grad():
                                            mine = z[use].argmax(1)
                                            best = score[use].argmax(1)
                                            sc = score[use].nan_to_num(neginf=0.0)
                                            own = sc[:, 0]  # cells[0]=сэмплированная клетка
                                            top = lp[use].argmax(1)
                                            sums[10] += float(search_sum)
                                            sums[11] += float(use.sum())
                                            sums[12] += float((mine == best).float().sum())
                                            sums[13] += float(
                                                (cells_t[use] != top[:, None]).all(1).float().sum())
                                            sums[14] += float(
                                                (sc.gather(1, mine[:, None])[:, 0] - own).sum())
                                            sums[15] += float(
                                                (sc.gather(1, best[:, None])[:, 0] - own).sum())
                            loss = loss_sum * (world_size / global_valid.to(policy_sum.dtype))
                        loss.backward()
                        if cuda_end is not None and cuda_start is not None:
                            cuda_end.record()
                            forward_backward_events.append((cuda_start, cuda_end))
                        else:
                            forward_backward_seconds += time.perf_counter() - cpu_forward_started
                        final_state = final_state.detach()
                        if all_lanes_active:
                            state = final_state
                        else:
                            with torch.no_grad():
                                state.hidden.index_copy_(0, active_lanes_device, final_state.hidden)
                                state.cell.index_copy_(0, active_lanes_device, final_state.cell)
                        with torch.no_grad():
                            sums[:6] += objective_metrics[:6]
                            sums[8:10] += objective_metrics[6:]
            sums[6] = evaluated_frames
            sums[7] = dense_frames
            gradient_sync_started = time.perf_counter()
            _allreduce_gradients(parameters, world_size=world_size)
            gradient_sync_seconds = time.perf_counter() - gradient_sync_started
            gradient_norm = None
            if actual.max_grad_norm is not None:
                gradient_norm = nn.utils.clip_grad_norm_(parameters, actual.max_grad_norm)
            optimizer_step_started = time.perf_counter()
            optimizer.step()
            optimizer_step_seconds = time.perf_counter() - optimizer_step_started

            _sum(sums)
            # 一次读回本批统计，也等待计时事件完成。
            totals = sums.tolist()
            for event_start, event_end in forward_backward_events:
                forward_backward_seconds += event_start.elapsed_time(event_end) / 1000.0

            count = max(totals[5], 1.0)
            row = {
                "total": (totals[0] + actual.value_coefficient * totals[1] - actual.entropy_coefficient * totals[2]) / count,
                "policy": totals[0] / count,
                "value": totals[1] / count,
                "win_value": totals[8] / count,
                "kl_reference": totals[9] / count,
                "entropy": totals[2] / count,
                "approx_kl": totals[3] / count,
                "clip_fraction": totals[4] / count,
                "valid_count": totals[5],
                "evaluated_frame_count": totals[6],
                "dense_frame_count": totals[7],
                "evaluated_frame_fraction": totals[6] / max(totals[7], 1.0),
                "search_loss": totals[10] / max(totals[11], 1.0),
                "search_labels": totals[11],
                "search_agree": totals[12] / max(totals[11], 1.0),
                "search_outside": totals[13] / max(totals[11], 1.0),
                "search_captured": totals[14] / max(totals[15], 1e-9),
                "rollout_selection_seconds": selection_seconds,
                "rollout_assembly_seconds": assembly_seconds,
                "forward_backward_seconds": forward_backward_seconds,
                "gradient_sync_seconds": gradient_sync_seconds,
                "optimizer_step_seconds": optimizer_step_seconds,
                "gradient_norm": 0.0 if gradient_norm is None else float(gradient_norm),
                **rollout_statistics,
            }
            metrics.append(row)
            if actual.target_kl is not None and row["approx_kl"] > actual.target_kl:
                stop_for_kl = True
                break
        if stop_for_kl:
            break
    return metrics
