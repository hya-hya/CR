"""用实战回报训练 V4 价值头及保守的出牌门。"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from native_runner.contracts import EpisodeConfigV1
from native_runner.semantic_subset import SEMANTIC_BASELINE_DECK
from native_runner.natobs_env import NativeObsEnv

from . import training_core
from .checkpoint import save_actor_critic_checkpoint
from .decoding import ShadowCandidateLegality
from .expert import FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS
from .factory import build_episode_tensorizer_v4, production_semantic_bundle
from .live_replays import (
    KING_IDS, LiveReplay, _partition, attested_rotation_end, load_legacy_replays, load_native_replay, observed_gate,
    raw_observation, terminal_return,
)
from .policy_session import load_policy_v4, sha256_file
from .tensors import RecurrentPolicyStateV4, concatenate_padded_tensor_records


SCHEMA = "v4-live-offline-rl.v2"
ARCHIVE_RULESET_ID = hashlib.sha256(b"v4-live-memory-observation-archive").hexdigest()


@dataclass
class Features:
    tag: str
    result: float
    source: str
    source_sha256: str
    kind: str
    ticks: Tensor
    policy: Tensor
    value: Tensor
    returns: Tensor
    gates: Tensor
    interval_ids: Tensor | None = None
    interval_steps: Tensor | None = None


def _decision_frames(replay: LiveReplay):
    slots = {}
    for frame in replay.frames:
        if frame.tick < FIRST_POLICY_DECISION_TICK or not _partition(frame.hand, frame.cycle, replay.deck):
            continue
        kings = {(item["x"], item["y"]) for item in frame.objects if item["cardId"] == -1 and item["hp"] > 0}
        if not KING_IDS.keys() <= kings:
            continue
        slots.setdefault(frame.tick // POLICY_DECISION_TICKS, frame)
    return list(slots.values())


def action_interval_targets(
    replay: LiveReplay, ticks: list[int], gates: list[int], legal: list[bool], costs: dict[int, int],
) -> tuple[Tensor, Tensor]:
    """把长区间的部署证据挂到可出牌且决策未知的观测，避免重复标注。"""
    ids = torch.full((len(ticks),), -1, dtype=torch.long)
    steps = torch.zeros(len(ticks))
    raw_index = {frame.tick: index for index, frame in enumerate(replay.frames)}
    next_id = 0
    last_end = -1
    for start, tick in enumerate(ticks):
        if tick < last_end or gates[start] == 1:
            continue
        end = attested_rotation_end(replay.frames, raw_index[tick], costs)
        if end is None:
            continue
        stop = bisect_left(ticks, end, lo=start + 1)
        if 1 in gates[start:stop]:
            continue
        eligible = [index for index in range(start, stop) if gates[index] == -1 and legal[index]]
        if not eligible:
            continue
        for index in eligible:
            next_tick = ticks[index + 1] if index + 1 < len(ticks) else end
            ids[index] = next_id
            steps[index] = (min(end, next_tick) - ticks[index]) / POLICY_DECISION_TICKS
        next_id += 1
        last_end = end
    return ids, steps


@torch.no_grad()
def extract_features(replay: LiveReplay, model, *, device: torch.device, gamma: float,
                     shaping: float, costs: dict[int, int], batch_steps: int) -> Features | None:
    episode = EpisodeConfigV1(
        ruleset_id=ARCHIVE_RULESET_ID, deck0=replay.deck, deck1=SEMANTIC_BASELINE_DECK, seed=1,
        decision_hz=20.0 / POLICY_DECISION_TICKS, event_driven_decisions=False,
    )
    adapter = NativeObsEnv(ruleset_id=episode.ruleset_id)
    adapter.begin(episode, replay.owner, episode_id=replay.tag)
    tensorizer = build_episode_tensorizer_v4(episode, actor_owner=0, reject_unknown_public_semantics=False)
    state = model.initial_state(1, device=device)
    ticks, labels, returns, legal_rows = [], [], [], []
    buffered, policy, value = [], [], []

    def flush():
        nonlocal state
        if not buffered:
            return
        batch = concatenate_padded_tensor_records(tuple(buffered)).to_model_input(device)
        encoded = model.encode_observation(batch, validate=False)
        n = len(buffered)
        starts = torch.zeros((n, 1), dtype=torch.bool, device=device)
        if training_core.training_ops is not None:
            hidden, last_h, last_c = training_core.training_ops.recurrent_cells(
                model._core_input(encoded).unsqueeze(1), state.hidden, state.cell, starts,
                *model.lstm_core.sequence_weights(),
            )
            hidden = hidden.squeeze(1)
            context = model._policy_context(encoded, hidden, torch.zeros_like(hidden))
            state = RecurrentPolicyStateV4(last_h, last_c)
            policy.append(context.policy_context.float().cpu())
            value.append(context.value_context.float().cpu())
        else:
            for step in range(n):
                context = model.advance_core(encoded.narrow_batch(step, 1), state)
                state = context.next_state
                policy.append(context.policy_context.float().cpu())
                value.append(context.value_context.float().cpu())
        buffered.clear()

    frames = _decision_frames(replay)
    for index, frame in enumerate(frames):
        observation = adapter.observe(raw_observation(frame, episode))
        if observation is None:
            continue
        if observation.terminal.ended:
            break
        if not ticks:
            tensorizer.start_episode(observation, initial_elixir={0: frame.elixir / 10000.0, 1: 6.0})
        host = tensorizer.tensorize(observation, validate=False)
        legal_act = bool(ShadowCandidateLegality(host.candidates, model.config).candidate_mask().any())
        gate = observed_gate(frame, frames[index + 1], costs) if index + 1 < len(frames) else None
        if gate is None or not legal_act:
            gate = -1
        potential = 0.0
        if shaping and sum(row["cardId"] == -1 for row in frame.objects) == 6:
            potential = sum(
                (1 if tower.owner == 0 else -1) * tower.hitpoints / tower.max_hitpoints
                for tower in observation.towers
            )
        ticks.append(observation.tick)
        labels.append(gate)
        legal_rows.append(legal_act)
        returns.append(terminal_return(frame.tick, replay.terminal_tick, replay.result, potential,
                                       gamma=gamma, shaping=shaping))
        buffered.append(host)
        if len(buffered) >= batch_steps:
            flush()
    flush()
    if ticks:
        tensorizer.end_episode()
    if len(ticks) < 60:
        return None
    interval_ids, interval_steps = action_interval_targets(replay, ticks, labels, legal_rows, costs)
    return Features(replay.tag, replay.result, str(replay.source), sha256_file(replay.source), replay.kind,
                    torch.tensor(ticks), torch.cat(policy), torch.cat(value),
                    torch.tensor(returns), torch.tensor(labels), interval_ids, interval_steps)


def split_replays(items: Sequence[Features], seed: int) -> tuple[list[Features], list[Features], list[Features]]:
    if len({item.tag for item in items}) != len(items) or len({item.source_sha256 for item in items}) != len(items):
        raise ValueError("离线训练输入含重复对局")
    groups = [[], [], []]
    for result in (-1.0, 1.0):
        bucket = sorted((item for item in items if item.result == result),
                        key=lambda item: hashlib.sha256(f"{seed}:{item.tag}".encode()).digest())
        if len(bucket) < 3:
            raise ValueError("训练、选型和盲测各需要至少一局可核验的胜局和败局")
        holdout = max(1, round(len(bucket) / 5))
        with_actions = [item for item in bucket if bool((item.gates == 1).any())]
        reserved = {item.tag for item in with_actions[:3]} if len(with_actions) >= 3 else set()
        fill = [item for item in bucket if item.tag not in reserved]
        if reserved:
            train = [with_actions[2], *fill[2 * (holdout - 1):]]
            validation = [with_actions[0], *fill[:holdout - 1]]
            test = [with_actions[1], *fill[holdout - 1:2 * (holdout - 1)]]
        else:
            train, validation, test = bucket[2 * holdout:], bucket[:holdout], bucket[holdout:2 * holdout]
        for group, part in zip(groups, (train, validation, test), strict=True):
            group.extend(part)
    return tuple(groups)


def join(items: Sequence[Features], device: torch.device) -> dict[str, Tensor]:
    result = {key: torch.cat([getattr(item, key) for item in items]).to(device)
              for key in ("policy", "value", "returns", "gates")}
    result["value_weight"] = torch.cat([torch.full_like(item.returns, 1.0 / len(item.returns)) for item in items]).to(device)
    gate_weights = [(item.gates >= 0).float() / max(1, int((item.gates >= 0).sum())) for item in items]
    result["gate_weight"] = torch.cat(gate_weights).to(device)
    if not bool(((result["gates"] >= -1) & (result["gates"] <= 1)).all()):
        raise ValueError("出牌门标签超出范围")
    for label, name in ((0, "wait"), (1, "act")):
        result[f"{name}_weight"] = torch.cat([
            (item.gates == label).float() / max(1, int((item.gates == label).sum())) for item in items
        ]).to(device)
    signs = torch.cat([torch.full_like(item.returns, item.result) for item in items]).to(device)
    balanced = torch.zeros_like(result["value_weight"])
    for sign in (-1, 1):
        mask = signs == sign
        balanced[mask] = result["value_weight"][mask] / result["value_weight"][mask].sum().clamp_min(1)
    result["balanced_value_weight"] = balanced
    group_ids, group_steps, interval_weights, kl_weights = [], [], [], []
    offset = 0
    for item, weights in zip(items, gate_weights, strict=True):
        ids = item.interval_ids if item.interval_ids is not None else torch.full_like(item.gates, -1)
        steps = item.interval_steps if item.interval_steps is not None else torch.zeros_like(item.returns)
        occupied = ids >= 0
        count = int(ids.max()) + 1
        group_ids.append(torch.where(occupied, ids + offset, ids))
        group_steps.append(steps)
        if count:
            interval_weights.append(torch.full((count,), 1.0 / count))
        covered = occupied | (weights > 0)
        kl_weights.append(covered.float() / max(1, int(covered.sum())))
        offset += count
    # 在 CPU 固定区间行号，避免每个梯度步骤在 GPU 上求变长布尔索引。
    ids = torch.cat(group_ids)
    rows = torch.where(ids >= 0)[0]
    result["interval_rows"] = rows.to(device)
    result["interval_ids"] = ids[rows].to(device)
    result["interval_steps"] = torch.cat(group_steps)[rows].to(device)
    result["interval_weight"] = (torch.cat(interval_weights) if interval_weights else torch.empty(0)).to(device)
    result["kl_weight"] = torch.cat(kl_weights).to(device)
    return result


def fixed_replay_split(items: Sequence[Features], split_report: dict) -> tuple[list[Features], ...]:
    lookup = {item.tag: item for item in items}
    if len(lookup) != len(items) or len({item.source_sha256 for item in items}) != len(items):
        raise ValueError("固定划分输入含重复对局")
    selected = set()
    groups = []
    for name in ("train", "validation", "test"):
        group = []
        for entry in split_report[name]["sources"]:
            tag = entry["tag"]
            item = lookup.get(tag)
            if tag in selected or item is None or item.source_sha256 != entry["sha256"]:
                raise ValueError(f"固定划分中的回放缺失、重复或来源已变化 {tag}")
            selected.add(tag)
            group.append(item)
        if not group:
            raise ValueError(f"固定划分为空 {name}")
        groups.append(group)
    if selected != set(lookup):
        raise ValueError("提取结果与固定划分覆盖的对局不一致")
    return tuple(groups)


def _weighted_mean(values: Tensor, weights: Tensor) -> Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1e-9)


def fit_critic(head, data: dict, *, epochs: int, lr: float, validation: dict | None = None,
               balance: float = 0.0, rehearsal=None) -> int:
    # 先分别按整局归一化，再混合自然频率与胜负均衡两个目标。
    natural = data["value_weight"]
    balanced = data["balanced_value_weight"]
    weights = (1 - balance) * natural / natural.sum() + balance * balanced / balanced.sum()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    best_epoch = 0
    best_state = deepcopy(head.state_dict()) if validation is not None else None
    best_score = value_statistics(head, validation)["balanced_mae"] if validation is not None else float("inf")
    for epoch in range(1, epochs + 1):
        estimate = head(data["value"]).squeeze(-1)
        expert = head(rehearsal.value_input).squeeze(-1) if rehearsal is not None else None
        if training_core.training_ops is not None:
            loss = training_core.training_ops.live_critic(
                estimate, data["returns"], weights, expert, rehearsal.returns if rehearsal is not None else None
            )
        else:
            loss = _weighted_mean(F.smooth_l1_loss(estimate, data["returns"], reduction="none"), weights)
            if expert is not None:
                loss = loss + F.smooth_l1_loss(expert, rehearsal.returns)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if validation is not None:
            score = value_statistics(head, validation)["balanced_mae"]
            if score < best_score:
                best_epoch, best_score, best_state = epoch, score, deepcopy(head.state_dict())
    if best_state is not None:
        head.load_state_dict(best_state)
    return best_epoch if validation is not None else epochs


def advantage_weights(returns: Tensor, predicted: Tensor, temperature: float) -> Tensor:
    if training_core.training_ops is not None:
        return training_core.training_ops.live_weights(returns, predicted, temperature, None)
    return ((returns - predicted).detach() / temperature).clamp(-1.386294361, 1.098612289).exp()


def conservative_weights(returns: Tensor, estimates: Tensor, temperature: float, penalty: float) -> Tensor:
    """交叉拟合的价值估计分歧越大，越少改变该帧的行为权重。"""
    if estimates.ndim != 2 or estimates.shape[1:] != returns.shape or not estimates.shape[0]:
        raise ValueError("价值预测必须按重复次数和训练帧排列")
    if training_core.training_ops is not None:
        return training_core.training_ops.live_weights(returns, estimates, temperature, penalty)
    residual = returns - estimates.mean(0)
    uncertainty = estimates.std(dim=0, correction=0)
    adjusted = residual.sign() * (residual.abs() - penalty * uncertainty).clamp_min(0)
    return advantage_weights(adjusted, torch.zeros_like(adjusted), temperature)


def critic_folds(train: Sequence[Features], seed: int, repeat: int):
    """按胜负分层，整局留出。首轮保持旧划分，后续轮次确定性重排。"""
    if len({item.tag for item in train}) != len(train) or len({item.source_sha256 for item in train}) != len(train):
        raise ValueError("交叉拟合不能使用重复对局")
    folds = [[], []]
    for score in (-1.0, 1.0):
        bucket = [item for item in train if item.result == score]
        if repeat:
            bucket.sort(key=lambda item: hashlib.sha256(f"{seed}:{repeat}:{item.tag}".encode()).digest())
        for index, item in enumerate(bucket):
            folds[index % 2].append(item)
    if sum(map(len, folds)) != len(train) or not all(folds):
        raise ValueError("交叉拟合需要两个非空的胜负对局分组")
    return folds


def crossfit_values(parent, train, device, *, epochs, lr, balance, repeats, seed, rehearsal=None):
    predictions = []
    for repeat in range(repeats):
        folds = critic_folds(train, seed, repeat)
        by_tag = {}
        for index, held in enumerate(folds):
            critic = deepcopy(parent)
            fit_critic(critic, join(folds[1 - index], device), epochs=epochs, lr=lr, balance=balance, rehearsal=rehearsal)
            with torch.no_grad():
                features = torch.cat([item.value for item in held]).to(device)
                estimates = critic(features).squeeze(-1).split([len(item.value) for item in held])
                by_tag.update((item.tag, value) for item, value in zip(held, estimates, strict=True))
        predictions.append(torch.cat([by_tag[item.tag] for item in train]))
    return torch.stack(predictions)


def project_gate_gradients(act: Tensor, wait: Tensor) -> tuple[Tensor, Tensor]:
    """去掉两个分类目标相互抵消的梯度分量。"""
    if training_core.training_ops is not None:
        return training_core.training_ops.project_gate(act, wait)
    act_norm = act.square().sum().clamp_min(1e-12)
    wait_norm = wait.square().sum().clamp_min(1e-12)
    conflict = (act @ wait).clamp_max(0.0)
    return act - conflict / wait_norm * wait, wait - conflict / act_norm * act


def projected_gate_update(last_layer, losses: dict, *, share: float, lr: float, kl: float) -> None:
    parameters = tuple(last_layer.parameters())
    act = torch.cat([grad.flatten() for grad in torch.autograd.grad(losses["act_weighted"], parameters, retain_graph=True)])
    wait = torch.cat([grad.flatten() for grad in torch.autograd.grad(losses["wait_weighted"], parameters, retain_graph=True)])
    penalty = torch.cat([grad.flatten() for grad in torch.autograd.grad(losses["policy_kl"], parameters)])
    if training_core.training_ops is not None:
        update = training_core.training_ops.projected_update(act, wait, penalty, share, kl, lr)
        with torch.no_grad():
            for param, part in zip(parameters, update.split([p.numel() for p in parameters]), strict=True):
                param.sub_(part.view_as(param))
        return
    act, wait = project_gate_gradients(act, wait)
    direction = share * act + (1 - share) * wait + kl * penalty
    # 单一尺度保持梯度投影的方向，逐参数预条件会重新引入冲突。
    scale = direction.norm().clamp_min(1.0)
    with torch.no_grad():
        offset = 0
        for parameter in parameters:
            size = parameter.numel()
            update = direction[offset:offset + size].view_as(parameter)
            parameter.sub_(update * (lr / scale))
            offset += size


def interval_action_nll(logp_wait: Tensor, ids: Tensor, steps: Tensor, count: int) -> Tensor:
    """按间隔内的等待概率计算至少出牌一次的负对数似然。"""
    selected = ids >= 0
    return _interval_nll(logp_wait[selected], ids[selected], steps[selected], count)


def _interval_nll(logp_wait: Tensor, ids: Tensor, steps: Tensor, count: int) -> Tensor:
    if training_core.training_ops is not None:
        return training_core.training_ops.interval_nll(logp_wait, ids, steps, count)
    log_wait = logp_wait.new_zeros(count).scatter_add(0, ids, logp_wait * steps)
    return -torch.log((-log_wait.expm1()).clamp_min(1e-12))


def gate_losses(logp: Tensor, data: dict, anchor: Tensor, advantage: Tensor, interval_weight: float) -> dict:
    if training_core.training_ops is not None:
        keys = ("gates", "gate_weight", "act_weight", "wait_weight", "kl_weight", "interval_weight")
        if data["interval_weight"].numel():
            keys += ("interval_ids", "interval_steps", "interval_rows")
        values = training_core.training_ops.gate_losses(
            logp, {key: data[key] for key in keys}, anchor, advantage, interval_weight
        )
        names = ("gate_nll", "advantage_weighted_gate_nll", "policy_kl", "predicted_act_rate",
                 "observed_act_rate", "act_nll", "wait_nll", "interval_nll", "act_weighted",
                 "wait_weighted", "balanced_advantage_nll")
        result = dict(zip(names, values, strict=True))
        if not data["interval_weight"].numel():
            result["interval_nll"] = None
        return result
    # 未知帧在精确动作损失中的权重为零，仍可单独提供区间证据。
    truth = data["gates"].clamp_min(0)
    weights = data["gate_weight"]
    nll = -logp.gather(1, truth[:, None]).squeeze(1)
    kl = (anchor.exp() * (anchor - logp)).sum(dim=-1)
    act_weights = data["act_weight"]
    wait_weights = data["wait_weight"]
    act_weighted = _weighted_mean(nll, act_weights * advantage)
    wait_weighted = _weighted_mean(nll, wait_weights * advantage)
    count = data["interval_weight"].numel()
    interval_nll = None
    if count:
        ids, steps = data["interval_ids"], data["interval_steps"]
        rows = data["interval_rows"]
        total_steps = steps.new_zeros(count).scatter_add(0, ids, steps)
        interval_advantage = steps.new_zeros(count).scatter_add(
            0, ids, advantage.index_select(0, rows) * steps,
        ) / total_steps.clamp_min(1e-9)
        interval_loss = _interval_nll(logp[:, 0].index_select(0, rows), ids, steps, count)
        interval_nll = _weighted_mean(interval_loss, data["interval_weight"])
        interval_weighted = _weighted_mean(interval_loss, data["interval_weight"] * interval_advantage)
        act_weighted = (act_weighted + interval_weight * interval_weighted) / (1 + interval_weight)
    return {
        "gate_nll": _weighted_mean(nll, weights),
        "advantage_weighted_gate_nll": _weighted_mean(nll, weights * advantage),
        "policy_kl": _weighted_mean(kl, data["kl_weight"]),
        "predicted_act_rate": _weighted_mean(logp[:, 1].exp(), weights),
        "observed_act_rate": _weighted_mean(truth.float(), weights),
        "act_nll": _weighted_mean(nll, act_weights),
        "wait_nll": _weighted_mean(nll, wait_weights),
        "interval_nll": interval_nll,
        "act_weighted": act_weighted,
        "wait_weighted": wait_weighted,
        "balanced_advantage_nll": (act_weighted + wait_weighted) / 2,
    }


@torch.no_grad()
def gate_statistics(head, data: dict, anchor: Tensor, advantage: Tensor, interval_weight: float) -> dict:
    values = gate_losses(head(data["policy"]).log_softmax(dim=-1), data, anchor, advantage, interval_weight)
    scalars = torch.stack([value for value in values.values() if value is not None]).tolist()
    if not all(math.isfinite(value) for value in scalars):
        raise FloatingPointError("出牌门指标非有限")
    iterator = iter(scalars)
    return {key: None if value is None else next(iterator) for key, value in values.items()}


@torch.no_grad()
def value_statistics(head, data: dict) -> dict:
    prediction = head(data["value"]).squeeze(-1)
    error = (prediction - data["returns"]).abs()
    return {"mae": float(_weighted_mean(error, data["value_weight"])),
            "balanced_mae": float(_weighted_mean(error, data["balanced_value_weight"])),
            "rmse": float(_weighted_mean(error.square(), data["value_weight"]).sqrt())}


def run_training(model, partitions, device: torch.device, args, *, previous_model=None, progress=None, rehearsal=None) -> dict:
    train, validation, _ = partitions
    items = [item for part in partitions for item in part]
    if len({item.tag for item in items}) != len(items) or len({item.source_sha256 for item in items}) != len(items):
        raise ValueError("强化学习划分存在重复对局或同源记录")
    all_data = [join(part, device) for part in partitions]
    train_data, validation_data, blind_data = all_data
    if any(not bool((data["gates"] == 1).any() and (data["gates"] == 0).any()) for data in all_data):
        raise ValueError("各划分需要同时包含可核验的出牌和等待窗口")
    parent_critic = deepcopy(model.value_head)
    parent_gate = deepcopy(model.gate_head).eval()
    for parameter in model.gate_head[:-1].parameters():
        parameter.requires_grad_(False)

    repeats = getattr(args, "crossfit_repeats", 1)
    penalty = getattr(args, "uncertainty_penalty", 0.0)
    balances = getattr(args, "critic_balances", (0.0,))
    trials = []
    best = math.inf
    for balance in balances:
        if progress:
            progress("价值头选型", candidate=len(trials) + 1, total=len(balances))
        critic = deepcopy(parent_critic)
        epoch = fit_critic(critic, train_data, epochs=args.critic_epochs, lr=args.critic_lr,
                           validation=validation_data, balance=balance, rehearsal=rehearsal)
        metrics = value_statistics(critic, validation_data)
        trials.append({"balance": balance, "epoch": epoch, **metrics})
        if metrics["balanced_mae"] < best:
            best = metrics["balanced_mae"]
            critic_epoch, critic_balance = epoch, balance
            model.value_head.load_state_dict(critic.state_dict())
    if not math.isfinite(best):
        raise FloatingPointError("价值头选型指标非有限")
    if progress:
        progress("价值交叉拟合", repeats=repeats)
    estimates = crossfit_values(
        parent_critic, train, device, epochs=critic_epoch, lr=args.critic_lr, balance=critic_balance,
        repeats=repeats, seed=getattr(args, "seed", 71), rehearsal=rehearsal,
    )
    with torch.no_grad():
        train_adv = conservative_weights(train_data["returns"], estimates, args.adv_temperature, penalty)
        advantages = [train_adv] + [
            advantage_weights(data["returns"], model.value_head(data["value"]).squeeze(-1), args.adv_temperature)
            for data in (validation_data, blind_data)
        ]
        anchors = [parent_gate(data["policy"]).log_softmax(dim=-1) for data in all_data]

    # 训练只更新最后一层。固定前缀每组只计算一次，不让测试数据参与候选拟合。
    candidate = model.gate_head
    with torch.no_grad():
        train_input = parent_gate[:-1](train_data["policy"])
        validation_input = parent_gate[:-1](validation_data["policy"])
    cached_validation = {**validation_data, "policy": validation_input}
    validation_baseline = gate_statistics(parent_gate, validation_data, anchors[1], advantages[1], args.interval_weight)
    best_gate = deepcopy(parent_gate.state_dict())
    best_epoch, best_share, best_score = 0, None, validation_baseline["balanced_advantage_nll"]
    history = []
    for index, share in enumerate(args.act_shares, 1):
        if progress:
            progress("出牌门选型", candidate=index, total=len(args.act_shares))
        candidate.load_state_dict(parent_gate.state_dict())
        optimizer = torch.optim.AdamW(candidate[-1].parameters(), lr=args.gate_lr, weight_decay=0.0) if args.gate_update == "adam" else None
        for epoch in range(1, args.gate_epochs + 1):
            logp = candidate[-1](train_input).log_softmax(dim=-1)
            losses = gate_losses(logp, train_data, anchors[0], train_adv, args.interval_weight)
            if rehearsal is not None:
                # 两个目标都加入同一复习项，按出牌占比加权后仍只计算一份。
                review = F.cross_entropy(candidate[-1](rehearsal.gate_input), rehearsal.gates)
                losses["act_weighted"] = losses["act_weighted"] + review
                losses["wait_weighted"] = losses["wait_weighted"] + review
            if optimizer is None:
                projected_gate_update(candidate[-1], losses, share=share, lr=args.gate_lr, kl=args.kl)
            else:
                if training_core.training_ops is not None:
                    loss = training_core.training_ops.gate_objective(
                        losses["act_weighted"], losses["wait_weighted"], losses["policy_kl"], share, args.kl
                    )
                else:
                    loss = share * losses["act_weighted"] + (1 - share) * losses["wait_weighted"] + args.kl * losses["policy_kl"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate[-1].parameters(), 1.0)
                optimizer.step()
            metrics = gate_statistics(candidate[-1], cached_validation, anchors[1], advantages[1], args.interval_weight)
            eligible = (metrics["policy_kl"] <= args.max_kl and metrics["act_nll"] <= validation_baseline["act_nll"]
                        and metrics["wait_nll"] <= validation_baseline["wait_nll"])
            history.append({"epoch": epoch, "act_share": share, "eligible": eligible, **metrics})
            score = metrics["balanced_advantage_nll"]
            if eligible and score < best_score:
                best_gate, best_epoch, best_share, best_score = deepcopy(candidate.state_dict()), epoch, share, score
    candidate.load_state_dict(best_gate)
    validation_act_matches = sum(bool((item.gates == 1).any()) for item in validation)
    gate_exported = best_epoch > 0 and validation_act_matches >= args.min_validation_act_matches
    result = {
        "rehearsal": rehearsal.summary if rehearsal is not None else None,
        "critic_balance": critic_balance, "critic_validation": trials,
        "crossfit_repeats": repeats, "mean_value_std": float(estimates.std(0, correction=0).mean()),
        "mean_weight_shift": float((train_adv - 1).abs().mean()),
        "critic_epoch": critic_epoch, "gate_epoch": best_epoch, "gate_act_share": best_share,
        "validation_act_matches": validation_act_matches, "gate_exported": gate_exported,
        "gate_validation": history, "splits": {},
    }
    for name, items, data, anchor, adv in zip(("train", "validation", "test"), partitions, all_data, anchors, advantages, strict=True):
        split = {
            "matches": len(items), "wins": sum(item.result > 0 for item in items),
            "frames": len(data["returns"]), "gate_act": int((data["gates"] == 1).sum()),
            "gate_wait": int((data["gates"] == 0).sum()),
            "interval_actions": data["interval_weight"].numel(),
            "value_parent": value_statistics(parent_critic, data),
            "value_trained": value_statistics(model.value_head, data),
            "gate_parent": gate_statistics(parent_gate, data, anchor, adv, args.interval_weight),
            "gate_trained": gate_statistics(candidate, data, anchor, adv, args.interval_weight),
            "sources": [{"tag": item.tag, "kind": item.kind, "file": item.source, "sha256": item.source_sha256}
                        for item in items],
        }
        split["gate_checkpoint"] = split["gate_trained"] if gate_exported else split["gate_parent"]
        if previous_model is not None:
            split["value_previous"] = value_statistics(previous_model.value_head, data)
            split["gate_previous"] = gate_statistics(previous_model.gate_head, data, anchor, adv, args.interval_weight)
        result["splits"][name] = split
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--logs", type=Path)
    source.add_argument("--reuse-feature-run", type=Path, help="复用已核验的特征和回放划分，跳过 CUDA 编码")
    parser.add_argument("--native-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--fixed-split", type=Path, help="沿用旧报告中的整局划分，并将旧权重作为对照")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--shaping", type=float, default=0.0)
    parser.add_argument("--max-losses", type=int, default=24)
    parser.add_argument("--batch-steps", type=int, default=24)
    parser.add_argument("--critic-epochs", type=int, default=100)
    parser.add_argument("--rehearsal-shards", type=int, default=0, help="复习源检查点已训练的分片数")
    parser.add_argument("--critic-balances", type=float, nargs="+", default=(0.0,),
                        help="自然分布与胜负均衡价值损失的混合比例，由选型集决定")
    parser.add_argument("--crossfit-repeats", type=int, default=1, help="整局两折交叉拟合的重复次数")
    parser.add_argument("--uncertainty-penalty", type=float, default=0.0, help="按价值估计标准差收缩优势")
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--gate-epochs", type=int, default=60)
    parser.add_argument("--gate-lr", type=float, default=1e-4)
    parser.add_argument("--gate-update", choices=("projected", "adam"), default="projected")
    parser.add_argument("--adv-temperature", type=float, default=0.5)
    parser.add_argument("--kl", type=float, default=2.0)
    parser.add_argument("--max-kl", type=float, default=0.02)
    parser.add_argument("--act-shares", type=float, nargs="+", default=(0.05, 0.1, 0.2),
                        help="出牌损失的候选权重，由选型集决定")
    parser.add_argument("--interval-weight", type=float, default=0.35)
    parser.add_argument("--min-validation-act-matches", type=int, default=3,
                        help="发布出牌门所需的独立精确出牌验证局数")
    training_core.add_training_core_argument(parser)
    args = parser.parse_args()
    scalars = (args.gamma, args.shaping, args.kl, args.max_kl, args.critic_lr, args.gate_lr, args.adv_temperature,
               args.interval_weight, args.uncertainty_penalty, *args.critic_balances, *args.act_shares)
    if not all(math.isfinite(value) for value in scalars):
        parser.error("训练参数必须为有限数")
    if not 0 < args.gamma <= 1 or args.shaping < 0 or args.kl < 0 or args.max_kl <= 0 or args.interval_weight < 0:
        parser.error("请检查折扣、奖励塑形和策略 KL 参数")
    if args.rehearsal_shards < 0:
        parser.error("复习分片数不能为负")
    if any(not 0 <= balance <= 1 for balance in args.critic_balances):
        parser.error("胜负均衡比例必须在 [0, 1] 内")
    if args.uncertainty_penalty < 0 or (args.uncertainty_penalty and args.crossfit_repeats < 2):
        parser.error("分歧惩罚必须非负，启用时至少需要两次交叉拟合")
    if min(args.crossfit_repeats, args.max_losses, args.batch_steps, args.critic_epochs, args.gate_epochs,
           args.min_validation_act_matches) < 1:
        parser.error("样本限制、批长和轮数必须为正")
    if min(args.critic_lr, args.gate_lr, args.adv_temperature) <= 0:
        parser.error("学习率和优势温度必须为正")
    if any(not 0 < share < 1 for share in args.act_shares):
        parser.error("出牌损失权重必须在 (0, 1) 内")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("请选择空的输出目录")
    started = time.monotonic()
    status = {}

    def progress(stage, **fields):
        status.update(fields)
        status.update(stage=stage, elapsed_s=round(time.monotonic() - started, 2))
        if "candidate" not in fields:
            status.pop("candidate", None)
            status.pop("total", None)
        temporary = args.out / ".rl-progress.tmp"
        temporary.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
        temporary.replace(args.out / "rl-progress.json")

    progress("加载权重")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    training_core.configure_training_core(args.training_core)
    loaded = load_policy_v4(args.checkpoint, device=device)
    model = loaded.model
    if model.config.critic_privileged:
        parser.error("此训练器要求单价值头 V4")
    if loaded.training_stage == "imitation-calibrated":
        parser.error("请从概率校准前的训练权重开始")
    previous_model = None
    fixed = None
    fixed_tags = set()
    comparison_report = args.fixed_split
    if comparison_report is None and args.reuse_feature_run is not None:
        comparison_report = args.reuse_feature_run / "report.json"
    if comparison_report is not None:
        prior = json.loads(comparison_report.read_text(encoding="utf-8"))
        if prior["parent_sha256"] != loaded.checkpoint_sha256:
            parser.error("固定划分的源权重与当前权重不同")
        if (prior["config"]["gamma"], prior["config"]["shaping"]) != (args.gamma, args.shaping):
            parser.error("固定划分对照需要相同的回报折扣与塑形参数")
        fixed = prior["splits"]
        fixed_tags = {entry["tag"] for part in fixed.values() for entry in part["sources"]}
        reference = prior["checkpoint"]
        previous_model = load_policy_v4(
            comparison_report.parent / reference["file"], device=device, expected_sha256=reference["sha256"],
        ).model
    feature_path = args.out / "features.pt"
    if args.reuse_feature_run is not None:
        progress("核验缓存")
        if args.native_jsonl:
            parser.error("复用特征时不能同时加入新的原生回放")
        replay_run = args.reuse_feature_run
        cached = json.loads((replay_run / "report.json").read_text(encoding="utf-8"))
        if (cached["schema"] != SCHEMA or cached["parent_sha256"] != loaded.checkpoint_sha256
                or (cached["config"]["gamma"], cached["config"]["shaping"]) != (args.gamma, args.shaping)):
            parser.error("特征的版本、源权重或回报参数不匹配")
        source_features = (replay_run / "features.pt").resolve()
        if cached["features_sha256"] != sha256_file(source_features):
            parser.error("复用特征的摘要不匹配")
        features = [Features(**fields) for fields in torch.load(source_features, map_location="cpu", weights_only=True)]
        fixed_replay_split(features, cached["splits"])
        rejected = Counter(cached["rejected"])
        feature_path.symlink_to(source_features)
    else:
        costs = {cid: int(spec.elixir_cost) for cid, spec in production_semantic_bundle().card_specs.items()
                 if spec.elixir_cost is not None}
        native = [load_native_replay(path) for path in args.native_jsonl]
        archive_ends = [(replay.terminal_time, replay.owner) for replay in native if replay.terminal_time > 0]
        if len(set(archive_ends)) != len(archive_ends):
            parser.error("原生存档包含同一内存采集的重复终局")
        progress("核验内存记录")
        legacy, rejected = load_legacy_replays(args.logs, native)
        eligible = [replay for replay in legacy if len(replay.frames) >= 70]
        positives = [replay for replay in eligible if replay.result > 0]
        losses = sorted((replay for replay in eligible if replay.result < 0),
                        key=lambda replay: hashlib.sha256(f"{args.seed}:{replay.tag}".encode()).digest())
        print(json.dumps({"event": "inventory", "native": len(native), "memory": len(legacy),
                          "eligible_wins": len(positives), "eligible_losses": len(losses), "rejected": rejected},
                         ensure_ascii=False), flush=True)
        features = []
        native_wins = [replay for replay in native if replay.result > 0]
        native_losses = [replay for replay in native if replay.result < 0]
        for replay in positives + native_wins + native_losses + losses:
            if fixed is not None and replay.tag not in fixed_tags:
                continue
            try:
                item = extract_features(replay, model, device=device, gamma=args.gamma, shaping=args.shaping,
                                        costs=costs, batch_steps=args.batch_steps)
            except (ValueError, RuntimeError) as error:
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                rejected[f"观测转换 {type(error).__name__}"] += 1
                print(json.dumps({"event": "reject", "tag": replay.tag, "reason": str(error)}, ensure_ascii=False), flush=True)
                continue
            if item is None:
                rejected["可张量化决策帧不足"] += 1
                continue
            features.append(item)
            progress("提取特征", matches=len(features), frames=sum(len(f.ticks) for f in features))
            print(json.dumps({"event": "features", "tag": item.tag, "result": item.result, "kind": item.kind,
                              "frames": len(item.ticks), "gate": dict(Counter(item.gates.tolist())),
                              "interval_actions": int(item.interval_ids.max()) + 1},
                             ensure_ascii=False), flush=True)
            if fixed is None and sum(item.result < 0 for item in features) >= args.max_losses:
                break
        torch.save([vars(item) for item in features], feature_path)
    partitions = fixed_replay_split(features, fixed) if fixed is not None else split_replays(features, args.seed)
    parent_gate = deepcopy(model.gate_head.state_dict())
    progress("准备训练", matches=len(features), frames=sum(len(f.ticks) for f in features))
    rehearsal = None
    if args.rehearsal_shards:
        from .rl_rehearsal import extract_rehearsal

        progress("提取模仿学习复习样本")
        rehearsal = extract_rehearsal(loaded, device, args.rehearsal_shards, min(24, args.batch_steps))
    report = run_training(model, partitions, device, args, previous_model=previous_model, progress=progress,
                          rehearsal=rehearsal)
    report.update({"schema": SCHEMA, "parent_sha256": loaded.checkpoint_sha256, "rejected": dict(rejected),
                   "features_sha256": sha256_file(feature_path),
                   "evaluation": "historical_regression" if fixed is not None else "held_out_matches",
                   "config": {key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(args).items() if key != "native_jsonl"},
                   "native_jsonl": [str(path) for path in args.native_jsonl]})
    if not report["gate_exported"]:
        if report["gate_epoch"] > 0:
            research = args.out / "checkpoint-gate-research.pt"
            research_id = save_actor_critic_checkpoint(
                research, model, update_step=loaded.update_step, training_stage="live-offline-gate-research",
                gamma_per_decision=args.gamma, extra={"live_offline_rl": report},
            )
            report["research_checkpoint"] = {"file": research.name, "sha256": sha256_file(research), "id": research_id}
        model.gate_head.load_state_dict(parent_gate)
    out = args.out / "checkpoint-live-offline-rl.pt"
    checkpoint_id = save_actor_critic_checkpoint(
        out, model, update_step=loaded.update_step, training_stage="live-offline-rl",
        gamma_per_decision=args.gamma, extra={"live_offline_rl": report},
    )
    report["checkpoint"] = {"file": out.name, "sha256": sha256_file(out), "id": checkpoint_id}
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    progress("完成", gate_exported=report["gate_exported"])
    print(json.dumps({"event": "complete", "gate_epoch": report["gate_epoch"], "checkpoint": report["checkpoint"],
                      "test": {k: v for k, v in report["splits"]["test"].items() if k != "sources"}},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
