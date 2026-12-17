"""Train UniversalCardPolicyV4 from sharded replay caches with stateful DDP."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Callable, Iterable, Iterator, Mapping, Sequence, cast

import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import training_core
from .cache import (
    ILCacheChunkRefV1,
    ILCacheSequenceDescriptorV1,
    ILCacheShardV1,
    LoadedILBatchV1,
    collate_loaded_il_batches,
    load_il_cache_index,
    load_il_cache_manifest,
    load_il_cache_shards,
)
from .checkpoint import (
    load_actor_critic_checkpoint,
    model_config_from_checkpoint_payload,
    save_actor_critic_checkpoint,
)
from .config import ModelConfigV4
from .factory import build_production_model_v4
from .imitation import (
    DEFAULT_IL_DELAY_NEIGHBOR_WEIGHT,
    DEFAULT_IL_GATE_ACT_WEIGHT,
    ILLossV4,
    ILLossWeightsV4,
    ILSequenceV4,
    imitation_loss,
)
from .imitation_validation import VALIDATION_STAT_COUNT, validation_metrics, validation_sums
from .forecast import anticipation_loss, future_labels
from .opponent import opponent_losses, opponent_metrics, opponent_sums, opponent_targets
from .learning import RecurrentEvaluationV4, evaluate_recurrent_sequence
from .resident_cache import PackedShard, ResidentCache
from .lane_batches import LaneCache, PreparedShard, host_limit_bytes
from .lane_graph import lane_step
from .model import UniversalCardPolicyV4
from .tensors import RecurrentPolicyStateV4
from .training_core import add_training_core_argument, configure_training_core


class _EpochAverage:
    """末轮每个分片组完成后等权平均一次，暂停和定期保存都不会增加采样次数。"""

    def __init__(self, policy: nn.Module, saved: dict | None, completed: int):
        self.params = dict(policy.named_parameters())
        self.count = completed
        self.mean = {}
        if completed:
            if not saved or saved["count"] != completed or saved["mean"].keys() != self.params.keys():
                raise ValueError("末轮平均权重与训练进度不一致")
            for key, param in self.params.items():
                value = saved["mean"][key]
                if value.shape != param.shape or value.dtype != param.dtype:
                    raise ValueError(f"末轮平均权重格式错误 {key}")
                self.mean[key] = value.to(param.device)

    @torch.no_grad()
    def update(self):
        self.count += 1
        if self.count == 1:
            self.mean = {key: param.clone() for key, param in self.params.items()}
        else:
            for key, param in self.params.items():
                self.mean[key].lerp_(param, 1 / self.count)

    @torch.no_grad()
    def apply(self):
        for key, param in self.params.items():
            param.copy_(self.mean[key])

    def state_dict(self):
        return {"count": self.count, "mean": self.mean}


@dataclass(frozen=True, slots=True)
class ReplayUnitV1:
    replay_tag: str
    sequence_indices: tuple[int, ...]
    sequence_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ShardTrainingPlanV1:
    summary_path: Path
    units: tuple[ReplayUnitV1, ...]

    @property
    def sequence_indices(self) -> tuple[int, ...]:
        return tuple(index for unit in self.units for index in unit.sequence_indices)

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return tuple(length for unit in self.units for length in unit.sequence_lengths)

    @property
    def replay_count(self) -> int:
        return len(self.units)

    @property
    def owner_frames(self) -> int:
        return sum(self.sequence_lengths)


class _DistributedImitationModule(nn.Module):
    """Put the complete recurrent forward under DDP reducer bookkeeping."""

    def __init__(self, policy: UniversalCardPolicyV4, *, fast_il: bool = False) -> None:
        super().__init__()
        self.policy = policy
        self.fast_il = fast_il

    def forward(
        self, sequence: ILSequenceV4, state: RecurrentPolicyStateV4, *, validate: bool, preencode_observations: bool,
        observations_prevalidated: bool = False,
    ) -> RecurrentEvaluationV4:
        return evaluate_recurrent_sequence(
            self.policy,
            sequence.observations,
            sequence.actions,
            sequence.episode_start,
            initial_state=state,
            gate_temperature=1.0,
            action_temperature=1.0,
            continue_temperature=1.0,
            validate=validate,
            preencode_observations=preencode_observations,
            observations_prevalidated=observations_prevalidated,
            batch_imitation_actions=True, fast_il=self.fast_il,
        )


def _validate_staged_observations(
    policy: UniversalCardPolicyV4, shard: ILCacheShardV1, *, block_size: int = 8192,
) -> None:
    """在裁剪前逐行检查分片。后续取批只重排或重复这些行，动作与时序仍逐批校验。"""
    obs = shard.observations
    for start in range(0, obs.batch_size, block_size):
        block = obs.narrow_batch(start, min(block_size, obs.batch_size - start))
        policy.validate_observation(block.to_model_input(obs.match_scalars.device))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_replay_tags(path: Path) -> set[str]:
    rows = [row.strip() for row in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(not row for row in rows):
        raise ValueError(f"replay tag file is empty or malformed: {path}")
    result = set(rows)
    if len(result) != len(rows):
        raise ValueError(f"replay tag file contains duplicates: {path}")
    return result


def _summary_paths(index_paths: Sequence[Path]) -> tuple[Path, ...]:
    result: list[Path] = []
    seen: set[Path] = set()
    for index_path in index_paths:
        index = load_il_cache_index(index_path)
        raw_shards = index.get("shards")
        if not isinstance(raw_shards, list):
            raise ValueError(f"cache index has no shards: {index_path}")
        for raw in raw_shards:
            if not isinstance(raw, Mapping):
                raise ValueError(f"cache index has an invalid shard: {index_path}")
            name = raw.get("summary_file")
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError(f"cache shard has no local summary file: {index_path}")
            path = (index_path.parent / name).resolve()
            if path in seen:
                raise ValueError(f"duplicate cache summary path: {path}")
            seen.add(path)
            result.append(path)
    if not result:
        raise ValueError("no cache shard summaries were selected")
    return tuple(result)


def _units_from_manifest(manifest: Mapping[str, object], selected_tags: set[str]) -> tuple[ReplayUnitV1, ...]:
    raw_descriptors = manifest.get("sequences")
    if not isinstance(raw_descriptors, list):
        raise ValueError("cache manifest has no sequence descriptors")
    by_tag: dict[str, list[tuple[int, ILCacheSequenceDescriptorV1]]] = {}
    for index, raw in enumerate(raw_descriptors):
        if not isinstance(raw, dict):
            raise ValueError("cache sequence descriptor is not an object")
        descriptor = ILCacheSequenceDescriptorV1(**raw)
        if descriptor.replay_tag in selected_tags:
            by_tag.setdefault(descriptor.replay_tag, []).append((index, descriptor))
    result: list[ReplayUnitV1] = []
    for replay_tag, rows in by_tag.items():
        ordered = sorted(rows, key=lambda row: row[1].owner)
        owners = [row[1].owner for row in ordered]
        if not 1 <= len(ordered) <= 2 or owners != sorted(set(owners)) or any(o not in (0, 1) for o in owners):
            raise ValueError(f"replay {replay_tag} has invalid owner lanes {owners}")
        result.append(
            ReplayUnitV1(
                replay_tag=replay_tag,
                sequence_indices=tuple(row[0] for row in ordered),
                sequence_lengths=tuple(row[1].length for row in ordered),
            )
        )
    return tuple(result)


def build_training_plan(
    index_paths: Sequence[Path], train_tags_path: Path, *, manifest_workers: int
) -> tuple[tuple[ShardTrainingPlanV1, ...], dict[str, object]]:
    """Build an exact split plan, with later indexes overriding earlier copies."""

    if manifest_workers <= 0:
        raise ValueError("manifest_workers must be positive")
    selected_tags = _read_replay_tags(train_tags_path)
    paths = _summary_paths(index_paths)
    with ThreadPoolExecutor(max_workers=min(manifest_workers, len(paths))) as pool:
        manifests = tuple(pool.map(load_il_cache_manifest, paths))

    latest: dict[str, tuple[int, ReplayUnitV1]] = {}
    duplicate_tags: set[str] = set()
    for path_index, manifest in enumerate(manifests):
        for unit in _units_from_manifest(manifest, selected_tags):
            if unit.replay_tag in latest:
                duplicate_tags.add(unit.replay_tag)
            latest[unit.replay_tag] = (path_index, unit)
    missing = selected_tags.difference(latest)
    if missing:
        examples = ", ".join(sorted(missing)[:8])
        raise ValueError(f"training split has {len(missing)} replay tags absent from caches: {examples}")

    by_path: dict[int, list[ReplayUnitV1]] = {}
    for path_index, unit in latest.values():
        by_path.setdefault(path_index, []).append(unit)
    plans = tuple(
        ShardTrainingPlanV1(
            summary_path=paths[path_index], units=tuple(sorted(units, key=lambda unit: unit.sequence_indices))
        )
        for path_index, units in sorted(by_path.items())
    )
    replay_count = sum(plan.replay_count for plan in plans)
    if replay_count != len(selected_tags):
        raise RuntimeError("training plan replay count disagrees with the split")
    return plans, {
        "cache_indexes": [str(path) for path in index_paths],
        "cache_index_sha256": {str(path): _sha256(path) for path in index_paths},
        "train_tags_path": str(train_tags_path),
        "train_tags_sha256": _sha256(train_tags_path),
        "selected_replays": replay_count,
        "selected_owner_sequences": sum(len(plan.sequence_indices) for plan in plans),
        "selected_owner_frames": sum(plan.owner_frames for plan in plans),
        "selected_shards": len(plans),
        "overridden_replay_copies": len(duplicate_tags),
    }


def _autocast_dtype(name: str) -> torch.dtype | None:
    return {"none": None, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def _compact_plan(
    plan: ShardTrainingPlanV1, state: RecurrentPolicyStateV4, start: int,
) -> tuple[ShardTrainingPlanV1, RecurrentPolicyStateV4]:
    """按原顺序同步收缩轨迹和循环状态，仅在整条轨迹结束后移除。"""
    plans, state = _compact_group((plan,), state, start)
    return plans[0], state


def _compact_group(
    plans: tuple[ShardTrainingPlanV1, ...], state: RecurrentPolicyStateV4, start: int,
) -> tuple[tuple[ShardTrainingPlanV1, ...], RecurrentPolicyStateV4]:
    """按跨分片的全局行号收缩状态，空计划占位以保持分片对应关系。"""
    compact, keep = _compact_layout(plans, start)
    if keep is None:
        return plans, state
    rows = torch.tensor(keep, device=state.hidden.device)
    return compact, state.index_select(rows)


def _compact_layout(
    plans: tuple[ShardTrainingPlanV1, ...], start: int,
) -> tuple[tuple[ShardTrainingPlanV1, ...], list[int] | None]:
    lengths = tuple(n for plan in plans for n in plan.sequence_lengths)
    if min(lengths) > start:
        return plans, None
    keep = [i for i, length in enumerate(lengths) if length > start]
    if not keep:
        raise ValueError("当前时间段没有剩余轨迹")
    compact = []
    for plan in plans:
        units = []
        for unit in plan.units:
            lanes = [(i, n) for i, n in zip(unit.sequence_indices, unit.sequence_lengths, strict=True) if n > start]
            if lanes:
                indices, remaining = zip(*lanes)
                units.append(ReplayUnitV1(unit.replay_tag, indices, remaining))
        compact.append(replace(plan, units=tuple(units)))
    return tuple(compact), keep


@lru_cache(maxsize=512)
def _balanced_ranges(lengths: tuple[int, ...], steps: int, maximum: int) -> tuple[tuple[int, int], ...]:
    """限定时间窗和计算帧数，先最小化更新数，再最大化最小批次的有效帧数。"""
    ends = sorted(lengths)
    budget = steps * len(ends)
    longest = ends[-1]
    live = [len(ends) - bisect_right(ends, i) for i in range(longest)]
    prefix = [0]
    for count in live:
        prefix.append(prefix[-1] + count)
    # 从每个可达起点到局末的最少更新数、最小有效批量及对应的下一起点。
    updates = [0] * (longest + 1)
    floor = [budget + 1] * (longest + 1)
    next_step = [longest] * longest
    for i in range(longest - 1, -1, -1):
        limit = min(longest, i + min(maximum, budget // live[i]))
        # 活跃数只减不增，起点越晚可达终点也越晚。取最远处可求出最少更新数。
        updates[i] = updates[limit] + 1
        best = 0
        for j in range(limit, i, -1):
            frames = prefix[j] - prefix[i]
            if updates[j] != updates[limit] or frames <= best:
                break
            quality = min(frames, floor[j])
            if quality > best:
                best = quality
                next_step[i] = j
        floor[i] = best
    result = []
    start = 0
    while start < longest:
        result.append((start, next_step[start] - start))
        start = next_step[start]
    return tuple(result)


def _chunk_ranges(
    group: Sequence[ShardTrainingPlanV1], steps: int, maximum: int | None = None, *, balance: bool = False,
) -> Iterator[tuple[int, int]]:
    """尾段按存活轨迹数扩展时间窗，保持计算帧数不超过本组首批。"""
    lengths = tuple(n for plan in group for n in plan.sequence_lengths)
    if balance:
        if maximum is None or maximum < steps:
            raise ValueError("均衡时间窗需要指定有效上限")
        yield from _balanced_ranges(lengths, steps, maximum)
        return
    longest = max(lengths)
    budget = steps * len(lengths)
    start = 0
    while start < longest:
        width = steps
        if maximum is not None:
            active = sum(n > start for n in lengths)
            width = min(maximum, budget // active)
        yield start, min(width, longest - start)
        start += width


def _training_chunks(
    shards: Sequence[ILCacheShardV1], plans: tuple[ShardTrainingPlanV1, ...],
    ranges: Iterable[tuple[int, int]], device: torch.device, *, compact: bool,
    steps: int, dummy: bool, loader: ThreadPoolExecutor | None,
) -> Iterator[tuple[ILSequenceV4, int, list[int] | None]]:
    """仅在 CPU 预组装下一批，状态收缩和设备拷贝留给训练线程。"""
    def prepare(start, width):
        nonlocal plans
        plans, keep = _compact_layout(plans, start) if compact else (plans, None)
        seq, frames = _masked_chunk(
            shards, plans, start=start, time_steps=width if compact else steps,
            device=torch.device("cpu") if loader else device, dummy=dummy, flat=compact,
        )
        return seq, frames, keep

    if loader is None:
        for span in ranges:
            yield prepare(*span)
        return
    spans = iter(ranges)
    pending = loader.submit(prepare, *next(spans))
    while pending is not None:
        seq, frames, keep = pending.result()
        span = next(spans, None)
        pending = loader.submit(prepare, *span) if span else None
        batch = collate_loaded_il_batches((LoadedILBatchV1(seq, frames),), device=device)
        yield batch.sequence, frames, keep


def _masked_chunk(
    shards: Sequence[ILCacheShardV1],
    plans: Sequence[ShardTrainingPlanV1],
    *,
    start: int,
    time_steps: int,
    device: torch.device,
    dummy: bool,
    flat: bool = False,
) -> tuple[ILSequenceV4, int]:
    batches: list[LoadedILBatchV1] = []
    active_steps: list[int] = []
    load_device = device if sum(bool(plan.units) for plan in plans) == 1 else None
    for shard, plan in zip(shards, plans, strict=True):
        if not plan.units:
            continue
        references: list[ILCacheChunkRefV1] = []
        for sequence_index, length in zip(plan.sequence_indices, plan.sequence_lengths, strict=True):
            steps = max(0, min(time_steps, length - start))
            reference_start = min(start, length - 1)
            references.append(
                ILCacheChunkRefV1(sequence_index=sequence_index, start=reference_start, steps=max(1, steps))
            )
            active_steps.append(0 if dummy else steps)
        batches.append(shard.load_batch(
            references, time_steps=time_steps, device=load_device, flat=flat,
        ))
    loaded = batches[0] if load_device is not None else collate_loaded_il_batches(batches, device=device)
    sequence = loaded.sequence
    # 缓存已屏蔽尾部填充。仅空轨迹借用末帧时需要再屏蔽该帧。
    if flat and all(active_steps):
        return sequence, sum(active_steps)
    active_lengths = torch.tensor(active_steps, device=device)[None, :]
    time = torch.arange(time_steps, device=device)[:, None]
    active = time < active_lengths
    sequence = replace(
        sequence,
        episode_start=sequence.episode_start & active,
        valid_mask=sequence.valid_mask & active,
        returns=torch.where(active, sequence.returns, torch.zeros_like(sequence.returns)),
        gate_loss_mask=(None if sequence.gate_loss_mask is None else sequence.gate_loss_mask & active),
        value_loss_mask=(None if sequence.value_loss_mask is None else sequence.value_loss_mask & active),
    )
    return sequence, sum(active_steps)


def _iter_loaded_groups(
    groups: Sequence[tuple[ShardTrainingPlanV1, ...]],
    *,
    first_group: int,
    rank: int,
    shards_per_rank: int,
    dummy_plan: ShardTrainingPlanV1,
    load_workers: int,
    prefetch: bool,
    prefetch_depth: int = 1,
    resident: ResidentCache | LaneCache | None = None,
):
    """并发解压后按训练计划取回，持有的预读分片数量有上限。"""
    if prefetch_depth < 1:
        raise ValueError("预读深度必须为正")
    if resident is not None and shards_per_rank != 1:
        raise ValueError("常驻缓存需要每组单分片")
    local_start = rank * shards_per_rank

    def local_group(index: int) -> tuple[ShardTrainingPlanV1, ...]:
        return groups[index][local_start : local_start + shards_per_rank]

    def load(plans: tuple[ShardTrainingPlanV1, ...]) -> tuple[tuple[ILCacheShardV1 | PackedShard | PreparedShard, ...], float]:
        started = time.perf_counter()
        if resident is None:
            shards = load_il_cache_shards([plan.summary_path for plan in plans], workers=load_workers)
        else:
            shards = (resident.load(plans[0].summary_path),)
        return shards, time.perf_counter() - started

    with (ThreadPoolExecutor(max_workers=prefetch_depth) if prefetch else nullcontext()) as loader:
        pending = {}
        cursor = first_group
        for index in range(first_group, len(groups)):
            plans = local_group(index)
            dummy = not plans
            if dummy:
                plans = (dummy_plan,)
            wait_started = time.perf_counter()
            if loader is None:
                shards, load_seconds = load(plans)
            else:
                while cursor < min(len(groups), index + prefetch_depth):
                    pending[cursor] = loader.submit(load, local_group(cursor) or (dummy_plan,))
                    cursor += 1
                shards, load_seconds = pending.pop(index).result()
                if cursor < len(groups):
                    pending[cursor] = loader.submit(load, local_group(cursor) or (dummy_plan,))
                    cursor += 1
            wait_seconds = time.perf_counter() - wait_started
            yield index, groups[index], plans, dummy, shards, load_seconds, wait_seconds
            del shards


_LOSS_HEADS = (
    ("gate", "gate_count"),
    ("candidate", "candidate_count"),
    ("target", "target_count"),
    ("delay", "delay_count"),
    ("continue_action", "continue_count"),
    ("value", "value_count"),
)


def _distributed_loss(
    losses: ILLossV4, weights: ILLossWeightsV4, *, world_size: int
) -> tuple[Tensor, Tensor]:
    total = losses.total * 0.0
    local_counts = torch.stack(
        [getattr(losses, count_name).detach().to(torch.float32) for _loss_name, count_name in _LOSS_HEADS]
    )
    local_sums = torch.stack(
        [
            getattr(losses, loss_name).detach().to(torch.float32) * local_counts[index]
            for index, (loss_name, _count_name) in enumerate(_LOSS_HEADS)
        ]
    )
    global_stats = torch.cat((local_counts, local_sums))
    if world_size > 1:
        dist.all_reduce(global_stats, op=dist.ReduceOp.SUM)
    if training_core.training_ops is not None:
        return training_core.training_ops.distributed_loss(
            total, [getattr(losses, name) for name, _ in _LOSS_HEADS],
            [getattr(weights, name) for name, _ in _LOSS_HEADS], local_counts, global_stats, world_size,
        )
    global_counts, global_sums = global_stats.chunk(2)
    denominator = global_counts.clamp_min(1.0)
    scales = local_counts * float(world_size) / denominator
    for index, (loss_name, _) in enumerate(_LOSS_HEADS):
        total = total + getattr(weights, loss_name) * getattr(losses, loss_name) * scales[index]
    return total, torch.stack((global_sums / denominator, global_counts))


def _loss_metrics(stats: Tensor) -> dict[str, float]:
    means, counts = stats.tolist()
    return {
        name: value
        for (loss_name, count_name), mean, count in zip(_LOSS_HEADS, means, counts, strict=True)
        for name, value in ((loss_name, mean), (count_name, count))
    }


def _broadcast_training_plan(
    rank: int, index_paths: Sequence[Path], train_tags_path: Path, manifest_workers: int
) -> tuple[tuple[ShardTrainingPlanV1, ...], dict[str, object]]:
    if not dist.is_initialized():
        return build_training_plan(index_paths, train_tags_path, manifest_workers=manifest_workers)
    payload: list[object | None] = [None]
    if rank == 0:
        try:
            plans, metadata = build_training_plan(index_paths, train_tags_path, manifest_workers=manifest_workers)
            payload[0] = {"plans": plans, "metadata": metadata}
        except Exception as error:  # broadcast the failure so peers do not hang
            payload[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(payload, src=0)
    result = payload[0]
    if not isinstance(result, dict):
        raise RuntimeError("rank 0 did not broadcast a training plan")
    if "error" in result:
        raise RuntimeError(str(result["error"]))
    return (cast(tuple[ShardTrainingPlanV1, ...], result["plans"]), cast(dict[str, object], result["metadata"]))


def _epoch_groups(
    plans: Sequence[ShardTrainingPlanV1], *, seed: int, epoch: int, group_size: int
) -> tuple[tuple[ShardTrainingPlanV1, ...], ...]:
    # TBPTT still computes padded lanes, so mixing a 300-frame shard with a
    # 1,200-frame shard wastes most of the tail.  Shuffle ties first, then
    # create length-homogeneous groups and randomize group order.  Every replay
    # remains present exactly once; only the epoch traversal order changes.
    rng = random.Random(seed + epoch)
    ordered = list(plans)
    rng.shuffle(ordered)
    ordered.sort(key=lambda plan: max(plan.sequence_lengths))
    groups = [tuple(ordered[start : start + group_size]) for start in range(0, len(ordered), group_size)]
    rng.shuffle(groups)
    return tuple(groups)


def _cosine_lr(step: int, *, total: int, warmup: int, peak: float, floor: float) -> float:
    """step 是已完成的更新数，恢复时直接用检查点游标定位。"""
    if not 0 <= step < total or not 0 <= warmup < total or not 0 < floor <= peak:
        raise ValueError("学习率调度参数或更新游标越界")
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def _write_json_line(path: Path, value: Mapping[str, object]) -> None:
    with path.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(value, sort_keys=True) + "\n")


def _validation_batches(plan: ShardTrainingPlanV1, lanes: int):
    """按轨迹数限制显存用量，同局两侧保留在一起。"""
    first = count = 0
    for index, unit in enumerate(plan.units):
        size = len(unit.sequence_indices)
        if count and count + size > lanes:
            yield replace(plan, units=plan.units[first:index])
            first, count = index, 0
        count += size
    if count:
        yield replace(plan, units=plan.units[first:])


@torch.no_grad()
def _evaluate_cache(
    module: _DistributedImitationModule,
    plans: Sequence[ShardTrainingPlanV1],
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    time_steps: int,
    autocast_dtype: torch.dtype | None,
    compact_batches: bool = False,
    validation_lanes: int | None = None,
    prefetch_depth: int = 1,
    resident: ResidentCache | None = None,
    on_chunk: Callable[[tuple[str, ...], ILSequenceV4, RecurrentEvaluationV4], None] | None = None,
) -> dict[str, float | int | None]:
    stats = torch.zeros(VALIDATION_STAT_COUNT, dtype=torch.float64, device=device)
    opponent_stats = torch.zeros((2, 12), dtype=torch.float64, device=device)
    training = module.training
    module.eval()

    def validation_shards():
        local = plans[rank::world_size]
        if module.fast_il and local:
            for _, group, _, _, shards, _, _ in _iter_loaded_groups(
                [(plan,) for plan in local], first_group=0, rank=0, shards_per_rank=1,
                dummy_plan=local[0], load_workers=1, prefetch=True, prefetch_depth=prefetch_depth,
                resident=resident,
            ):
                shard = shards[0] if resident is None else resident.stage(group[0].summary_path, shards[0], device)
                yield group[0], shard
                del shard
        else:
            for plan in local:
                yield plan, load_il_cache_shards((plan.summary_path,))[0]

    try:
        for plan, shard in validation_shards():
            prechecked = module.fast_il and resident is not None
            if prechecked:
                _validate_staged_observations(module.policy, shard)
            batches = _validation_batches(plan, validation_lanes) if validation_lanes is not None else (
                replace(plan, units=plan.units[first:first + 8]) for first in range(0, plan.replay_count, 8)
            )
            for batch_plan in batches:
                replay_tags = tuple(unit.replay_tag for unit in batch_plan.units for _ in unit.sequence_indices)
                state = module.policy.initial_state(len(batch_plan.sequence_indices), device=device)
                longest = max(batch_plan.sequence_lengths)
                compact = compact_batches and on_chunk is None
                for start in range(0, longest, time_steps):
                    if compact:
                        batch_plan, state = _compact_plan(batch_plan, state, start)
                    sequence, _ = _masked_chunk(
                        (shard,), (batch_plan,), start=start, device=device, dummy=False, flat=compact,
                        time_steps=min(time_steps, longest - start) if compact else time_steps,
                    )
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                        evaluation = module(sequence, state, validate=True, preencode_observations=True,
                                            observations_prevalidated=prechecked)
                        state = evaluation.final_state
                    stats += validation_sums(sequence, evaluation)
                    if evaluation.opponent_logits is not None:
                        targets = opponent_targets(sequence, module.policy.horizons, module.policy.opponent_costs)
                        source = int(sequence.opponent_memory is not None)
                        opponent_stats[source] += opponent_sums(evaluation.opponent_logits, targets)
                    if on_chunk is not None:
                        on_chunk(replay_tags, sequence, evaluation)
            del shard
        if world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.all_reduce(opponent_stats, op=dist.ReduceOp.SUM)
        return {**validation_metrics(stats), **opponent_metrics(opponent_stats)}
    finally:
        module.train(training)


def _aux_metrics(auxiliary, args):
    if auxiliary is None:
        return {}
    names = ["anticipation"] if args.anticipation_weight else []
    if args.opponent_weight:
        names.extend(("opponent_elixir_loss", "opponent_cycle_loss", "opponent_timing_loss", "opponent_card_loss"))
    return dict(zip(names, auxiliary.detach().flatten().tolist(), strict=True))


def _training_device(expected_world_size: int):
    """单卡无需进程组，多卡沿用 torchrun 分配的设备与 NCCL。"""
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size != expected_world_size or size < 1:
        raise RuntimeError(f"预期 {expected_world_size} 个训练进程，实际 {size} 个")
    if size == 1 and int(os.environ.get("RANK", "0")) != 0:
        raise RuntimeError("单卡训练进程编号必须为 0")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") if size == 1 else os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if size == 1:
        return 0, 1, device
    dist.init_process_group(backend="nccl", device_id=device)
    return dist.get_rank(), dist.get_world_size(), device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, action="append", required=True)
    parser.add_argument("--train-tags", type=Path, required=True)
    parser.add_argument("--validation-tags", type=Path, help="独立的对局标签，每个 epoch 结束后验证")
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--evaluate-checkpoint", type=Path, help="只评估 checkpoint 的独立对局并写出指标")
    parser.add_argument("--stop-after-groups", type=int, help="本次完成指定组数即保存并暂停，不改变总计划")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--time-steps", type=int, default=32)
    parser.add_argument("--shards-per-rank", type=int, default=6)
    parser.add_argument("--validation-lanes", type=int, help="验证批次轨迹上限，默认每批八局")
    parser.add_argument("--manifest-workers", type=int, default=32)
    parser.add_argument("--load-workers", type=int, default=6)
    parser.add_argument(
        "--prefetch-shards", action=argparse.BooleanOptionalAction, default=None,
        help="后台预读下一组缓存，单进程且每组一片时默认开启",
    )
    parser.add_argument("--prefetch-depth", type=int, default=1, help="最多并行预读的分片组数")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--cosine-min-lr", type=float, help="指定余弦衰减终值，默认保持恒定学习率")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--timing-weight", type=float, help="出手门和延迟的损失倍率，续训沿用检查点")
    parser.add_argument("--gate-act-weight", type=float, help="ACT 损失权重，续训时默认沿用 checkpoint")
    parser.add_argument(
        "--gate-prior-correction", action=argparse.BooleanOptionalAction, default=None,
        help="对加权训练的 ACT 门概率做先验校正，续训时默认沿用 checkpoint",
    )
    parser.add_argument(
        "--trusted-actions-only", action=argparse.BooleanOptionalAction, default=True,
        help="命令未获核验时屏蔽所有动作损失，价值损失仍使用独立掩码",
    )
    parser.add_argument("--delay-neighbor-weight", type=float, default=DEFAULT_IL_DELAY_NEIGHBOR_WEIGHT)
    parser.add_argument("--opponent-weight", type=float, help="对手圣水、牌序和后续出牌的平均损失权重")
    parser.add_argument("--anticipation-weight", type=float, help="训练时预测后续出牌的辅助损失权重")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every-groups", type=int, default=50)
    parser.add_argument("--max-groups", type=int, help="limit each epoch for an explicit end-to-end smoke run")
    parser.add_argument("--expected-world-size", type=int, default=8)
    parser.add_argument("--autocast", choices=("none", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--compact-batches", action=argparse.BooleanOptionalAction, default=True,
                        help="单卡 C++ 预编码时复用扁平张量并移除已结束轨迹")
    parser.add_argument("--validate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preencode-observations", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--location-head-stable", action=argparse.BooleanOptionalAction, default=None,
        help="启用位置头数值稳定化（fp32+有界FiLM+QK-Norm），续训或评估时默认沿用 checkpoint",
    )
    parser.add_argument("--balance-chunks", action="store_true", help="在相同更新数下提高最小批次的有效帧数")
    parser.add_argument("--max-time-steps", type=int, help="尾段自适应时间窗上限，默认保持固定时间窗")
    parser.add_argument("--fast-il", action="store_true", help="裁剪空尾列并融合无中途重置的循环计算")
    parser.add_argument("--delay-phase", action="store_true", help="学习相邻决策窗的延迟偏置")
    parser.add_argument("--lane-graph", action="store_true", help="单动作分路模型使用稀疏批次和 CUDA 图")
    parser.add_argument("--average-last-epoch", action="store_true", help="在余弦调度末轮按组平均模型参数")
    parser.add_argument("--lane-encoder", action="store_true", help="按阵营和左右路汇总，出牌时计算落点特征")
    parser.add_argument("--light-encoder", action="store_true", help="使用两层关系编码器和单个空间残差块")
    parser.add_argument("--resident-gib", type=float, default=0.0, help="跨轮复用的分片显存预算")
    parser.add_argument("--stage-shard", action="store_true", help="整片按原存储精度送入显存，在显卡上按时间取批")
    parser.add_argument("--prefetch-chunks", action="store_true", help="后台预组装下一时间块")
    add_training_core_argument(parser)
    args = parser.parse_args()
    if args.validation_lanes is not None and args.validation_lanes < 2:
        parser.error("验证至少需要容纳一局双侧轨迹")
    positive = (
        args.epochs,
        args.time_steps,
        args.shards_per_rank,
        args.manifest_workers,
        args.load_workers,
        args.prefetch_depth,
        args.torch_threads,
        args.learning_rate,
        args.max_grad_norm,
        args.gamma,
        args.log_every,
        args.save_every_groups,
        args.expected_world_size,
    )
    if any(not math.isfinite(value) or value <= 0 for value in positive) or args.weight_decay < 0:
        raise ValueError("training counts and rates must be positive")
    if args.warmup_steps < 0 or (args.warmup_steps and args.cosine_min_lr is None):
        parser.error("预热步数须非负，启用预热时请指定 --cosine-min-lr")
    if args.cosine_min_lr is not None and not 0 < args.cosine_min_lr <= args.learning_rate:
        parser.error("余弦衰减终值须为正且不超过峰值学习率")
    if args.gate_act_weight is not None and (not math.isfinite(args.gate_act_weight) or args.gate_act_weight <= 0.0):
        parser.error("--gate-act-weight 必须是有限正数")
    if not 0.0 <= args.delay_neighbor_weight <= 1.0 / 3.0:
        raise ValueError("delay neighbor weight must be in [0, 1/3]")
    if args.stop_after_groups is not None and (args.stop_after_groups <= 0 or args.evaluate_checkpoint):
        parser.error("暂停组数须为正，且仅用于训练")
    if args.max_groups is not None and args.max_groups <= 0:
        raise ValueError("max_groups must be positive")
    if args.evaluate_checkpoint is not None and args.validation_tags is None:
        parser.error("--evaluate-checkpoint 需要 --validation-tags")
    if args.validation_tags is not None:
        overlap = _read_replay_tags(args.train_tags) & _read_replay_tags(args.validation_tags)
        if overlap:
            parser.error(f"训练与验证共享 {len(overlap)} 个对局")
    if not torch.cuda.is_available():
        raise RuntimeError("stateful cache training requires CUDA")
    configure_training_core(args.training_core)

    rank, world_size, device = _training_device(args.expected_world_size)
    compact_batches = (
        args.compact_batches and world_size == 1
        and args.preencode_observations and args.training_core == "cpp"
    )
    if not math.isfinite(args.resident_gib) or args.resident_gib < 0 or (args.resident_gib and not args.stage_shard):
        parser.error("常驻缓存需要启用 --stage-shard 并指定有效预算")
    # 至少给解压、模型、激活和优化器留出启动时可用显存的一半。
    resident = None
    if args.resident_gib:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        resident = ResidentCache(min(int(args.resident_gib * 2**30), free_bytes // 2))
    if args.stage_shard and (not compact_batches or args.shards_per_rank != 1 or args.prefetch_chunks):
        parser.error("分片驻留显存需要单卡单分片紧凑训练，不能同时在主机预取时间块")
    if (args.max_time_steps is not None or args.prefetch_chunks) and not compact_batches:
        parser.error("自适应时间窗和批次预取需要单卡 C++ 预编码及紧凑批次")
    if args.balance_chunks and args.max_time_steps is None:
        parser.error("--balance-chunks 需要 --max-time-steps")
    if args.max_time_steps is not None and args.max_time_steps < args.time_steps:
        parser.error("时间窗上限不能小于基础时间窗")
    prefetch_shards = args.prefetch_shards
    if prefetch_shards is None:
        prefetch_shards = world_size == 1 and args.shards_per_rank == 1
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index_paths = tuple(path.resolve() for path in args.index)
    train_tags_path = args.train_tags.resolve()
    output_dir = args.output_dir.resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    preflight_started = time.perf_counter()
    plans, dataset_metadata = _broadcast_training_plan(rank, index_paths, train_tags_path, args.manifest_workers)
    validation_plans = ()
    if args.validation_tags is not None:
        validation_plans, validation_metadata = _broadcast_training_plan(
            rank, index_paths, args.validation_tags.resolve(), args.manifest_workers,
        )
        dataset_metadata.update({
            "validation_tags_path": validation_metadata["train_tags_path"],
            "validation_tags_sha256": validation_metadata["train_tags_sha256"],
            "validation_replays": validation_metadata["selected_replays"],
        })
    preflight_s = time.perf_counter() - preflight_started
    if not plans:
        raise ValueError("training split selected no cache shards")

    raw_checkpoint_payload = None
    if args.evaluate_checkpoint is not None:
        raw_checkpoint_payload = torch.load(
            args.evaluate_checkpoint.resolve(), map_location=device, weights_only=False
        )
        model_config = model_config_from_checkpoint_payload(raw_checkpoint_payload)
        if args.location_head_stable is not None and args.location_head_stable != model_config.location_head_stable:
            parser.error("--location-head-stable 与评估检查点的模型配置不一致")
    elif args.resume is not None:
        raw_checkpoint_payload = torch.load(args.resume.resolve(), map_location="cpu", weights_only=False)
        model_config = model_config_from_checkpoint_payload(raw_checkpoint_payload)
        if args.location_head_stable is not None and args.location_head_stable != model_config.location_head_stable:
            parser.error("--location-head-stable 与续训检查点的模型配置不一致")
    else:
        model_config = ModelConfigV4(location_head_stable=bool(args.location_head_stable))

    if args.delay_phase:
        if raw_checkpoint_payload is not None and not model_config.delay_phase:
            parser.error("延迟相位设置与检查点不一致")
        model_config = replace(model_config, delay_phase=True)
    if args.lane_encoder:
        if args.light_encoder:
            parser.error("分路编码器与轻量关系编码器不能同时指定")
        lane = model_config.with_lane_encoder()
        if raw_checkpoint_payload is not None and lane != model_config:
            parser.error("分路编码器与检查点不一致")
        model_config = lane
    if args.light_encoder:
        if model_config.lane_encoder:
            parser.error("轻量关系编码器与检查点不一致")
        light = replace(model_config, transformer_layers=2, transformer_ffn_dim=512,
                        attention_heads=4, spatial_hidden_channels=32, spatial_res_blocks=1)
        if raw_checkpoint_payload is not None and light != model_config:
            parser.error("轻量结构与检查点不一致")
        model_config = light
    if args.evaluate_checkpoint is None:
        saved_weight = ((raw_checkpoint_payload or {}).get("extra") or {}).get("anticipation_weight", 0.0)
        if args.anticipation_weight is None:
            args.anticipation_weight = saved_weight
        if not math.isfinite(args.anticipation_weight) or args.anticipation_weight < 0:
            parser.error("后续出牌监督权重必须非负且有限")
        if args.anticipation_weight and not (model_config.lane_encoder and args.fast_il):
            parser.error("后续出牌监督需要分路模型与 --fast-il")
        if args.resume and (saved_weight != args.anticipation_weight
                            or bool(saved_weight) != model_config.anticipation):
            parser.error("续训必须沿用原后续出牌监督设置")
        saved_opponent = ((raw_checkpoint_payload or {}).get("extra") or {}).get("opponent_weight", 0.0)
        if args.opponent_weight is None:
            args.opponent_weight = saved_opponent
        if not math.isfinite(args.opponent_weight) or args.opponent_weight < 0:
            parser.error("对手监督权重必须非负且有限")
        if args.opponent_weight and not (model_config.lane_encoder and args.fast_il):
            parser.error("对手监督需要分路模型与 --fast-il")
        if args.resume and (saved_opponent != args.opponent_weight
                            or bool(saved_opponent) != model_config.opponent_prediction):
            parser.error("续训必须沿用原对手监督设置")
        model_config = replace(model_config, anticipation=bool(args.anticipation_weight),
                               opponent_prediction=bool(args.opponent_weight))
    if args.fast_il and not compact_batches:
        parser.error("--fast-il 需要单卡紧凑批次与 C++ 预编码")
    graph_cache = None
    graphs = {}
    if args.lane_graph:
        if not (args.lane_encoder and args.fast_il and args.stage_shard and args.validate and
                args.trusted_actions_only and args.autocast == "bfloat16" and args.anticipation_weight and
                not args.evaluate_checkpoint):
            parser.error("--lane-graph 需要单卡分路模型、BF16、完整校验、可信动作、整片取批和后续出牌监督")
        limit = resident.limit if resident else 0
        graph_cache = LaneCache(max(0, limit - 512 * 2**20), host_limit_bytes() if limit else 0)
        if resident:
            resident.limit = min(limit, 512 * 2**20)
    policy = build_production_model_v4(device=device, config=model_config)
    training_module = _DistributedImitationModule(policy, fast_il=args.fast_il)
    autocast_dtype = _autocast_dtype(args.autocast)
    log_path = output_dir / "train-metrics.jsonl"

    def evaluate_checkpoint(epoch: int, step: int) -> None:
        metrics = _evaluate_cache(
            training_module, validation_plans, device=device, rank=rank, world_size=world_size,
            time_steps=args.time_steps, autocast_dtype=autocast_dtype, compact_batches=compact_batches,
            validation_lanes=args.validation_lanes, prefetch_depth=args.prefetch_depth, resident=resident,
        )
        if rank == 0:
            row = {"event": "validation", "epoch": epoch, "update_step": step, **metrics}
            print(json.dumps(row, sort_keys=True), flush=True)
            _write_json_line(log_path, row)

    def check_training_split(payload: Mapping[str, object]) -> None:
        extra = payload.get("extra")
        if not isinstance(extra, Mapping) or extra.get("train_tags_sha256") != dataset_metadata["train_tags_sha256"]:
            raise ValueError("checkpoint 的训练划分未匹配，无法保证独立验证")

    if args.evaluate_checkpoint is not None:
        try:
            payload = load_actor_critic_checkpoint(
                args.evaluate_checkpoint, policy, map_location=device, payload=raw_checkpoint_payload
            )
            check_training_split(payload)
            evaluate_checkpoint(-1, int(payload["update_step"]))
        finally:
            if world_size > 1:
                dist.destroy_process_group()
        return
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, fused=True
    )
    start_epoch = 0
    start_group = 0
    update_step = 0
    previous_options = {}
    if args.resume is not None:
        # 单卡检查点包含本进程的随机状态，随机数生成器需要 CPU 字节张量。
        payload = load_actor_critic_checkpoint(
            args.resume.resolve(), policy, optimizer=optimizer, map_location="cpu",
            restore_rng=world_size == 1, payload=raw_checkpoint_payload,
        )
        if payload.get("training_stage") == "imitation-calibrated":
            parser.error("请从校准前的训练 checkpoint 续训")
        if validation_plans:
            check_training_split(payload)
        update_step = int(payload["update_step"])
        extra = payload.get("extra")
        if not isinstance(extra, Mapping):
            raise ValueError("resume checkpoint has no cache training cursor")
        previous_options = extra
        if bool(extra.get("lane_graph", False)) != args.lane_graph:
            parser.error("续训必须沿用原 --lane-graph 设置")
        if bool(extra.get("average_last_epoch", False)) != args.average_last_epoch:
            parser.error("续训必须沿用原 --average-last-epoch 设置")
        if bool(extra.get("fast_il", False)) != args.fast_il:
            parser.error("续训必须沿用原 --fast-il 设置")
        start_epoch = int(extra.get("next_epoch", 0))
        start_group = int(extra.get("next_group", 0))
    saved_timing = previous_options.get("timing_weight", 1.0)
    if args.timing_weight is None:
        args.timing_weight = saved_timing
    if args.resume and args.timing_weight != saved_timing:
        parser.error("恢复训练的时机权重与检查点不一致")
    if not math.isfinite(args.timing_weight) or args.timing_weight <= 0:
        parser.error("--timing-weight 必须是有限正数")
    if args.gate_act_weight is None:
        args.gate_act_weight = float(previous_options.get("gate_act_weight", DEFAULT_IL_GATE_ACT_WEIGHT))
    if args.gate_prior_correction is None:
        args.gate_prior_correction = bool(previous_options.get("gate_prior_correction", False))
    if args.gate_prior_correction and args.gate_act_weight < 1.0:
        parser.error("--gate-prior-correction 需要 ACT 权重 ≥ 1")

    ddp = (DistributedDataParallel(
        training_module, device_ids=[device.index], output_device=device.index,
        broadcast_buffers=False)
        if world_size > 1 else training_module)
    group_width = world_size * args.shards_per_rank

    def epoch_groups(epoch: int):
        groups = _epoch_groups(plans, seed=args.seed, epoch=epoch, group_size=group_width)
        return groups[:args.max_groups]

    if args.resume and bool(previous_options.get("balance_chunks", False)) != args.balance_chunks:
        parser.error("续训必须沿用原时间窗均衡策略")
    if args.resume and (previous_options.get("max_time_steps") != args.max_time_steps or
                        (args.max_time_steps is not None and previous_options.get("time_steps") != args.time_steps)):
        parser.error("续训需要沿用原时间窗计划")
    schedule = previous_options.get("lr_schedule")
    if args.cosine_min_lr is not None or schedule is not None:
        if args.resume and schedule is None:
            parser.error("恒定学习率检查点不能直接恢复为余弦调度")
        if args.resume:
            check_training_split(payload)
            plan_options = {
                "seed": args.seed, "time_steps": args.time_steps, "epochs": args.epochs,
                "shards_per_rank": args.shards_per_rank, "world_size": world_size,
                "max_groups": args.max_groups,
                "cache_index_sha256": dataset_metadata["cache_index_sha256"],
            }
            if any(previous_options.get(key) != value for key, value in plan_options.items()):
                parser.error("余弦调度续训必须沿用原数据和分组计划")
        # 每组按最长轨迹补齐，不能用总帧数除以批量估计更新数。
        total = sum(
            sum(1 for _ in _chunk_ranges(
                group, args.time_steps, args.max_time_steps, balance=args.balance_chunks,
            ))
            for epoch in range(args.epochs) for group in epoch_groups(epoch)
        )
        if args.cosine_min_lr is not None:
            requested = dict(total=total, warmup=args.warmup_steps, peak=args.learning_rate, floor=args.cosine_min_lr)
            if schedule is not None and requested != schedule:
                parser.error("恢复训练的学习率调度与检查点不一致")
            schedule = requested
        if schedule["total"] != total or schedule["warmup"] >= total:
            parser.error("学习率调度与训练计划不匹配，请核对轮数、数据划分和预热步数")
    if args.average_last_epoch and schedule is None:
        parser.error("末轮权重平均需要固定的余弦调度计划")
    average = None
    weights = ILLossWeightsV4.for_timing(args.timing_weight)
    parameter_count = sum(parameter.numel() for parameter in policy.parameters())
    total_frames = sum(
        plan.owner_frames for epoch in range(args.epochs) for group in epoch_groups(epoch) for plan in group
    )
    previous_frames = sum(
        plan.owner_frames for epoch in range(start_epoch + 1)
        for group in epoch_groups(epoch)[:start_group if epoch == start_epoch else None] for plan in group
    )
    run_started = time.perf_counter()
    processed_frames = previous_frames
    dropped_legacy_expert_frames = previous_options.get("dropped_legacy_expert_frames", 0)
    completed_groups = 0

    if rank == 0:
        startup = {
            "event": "startup",
            "world_size": world_size,
            "parameter_count": parameter_count,
            "time_steps": args.time_steps,
            "shards_per_rank": args.shards_per_rank,
            "prefetch_shards": prefetch_shards,
            "prefetch_depth": args.prefetch_depth,
            "prefetch_chunks": args.prefetch_chunks,
            "stage_shard": args.stage_shard,
            "resident_gib": args.resident_gib,
            "resident_limit_bytes": (resident.limit if resident else 0) + (graph_cache.limit if graph_cache else 0),
            "host_limit_bytes": graph_cache.host_limit if graph_cache else 0,
            "fast_il": args.fast_il,
            "lane_graph": args.lane_graph,
            "average_last_epoch": args.average_last_epoch,
            "light_encoder": args.light_encoder,
            "lane_encoder": model_config.lane_encoder,
            "delay_phase": model_config.delay_phase,
            "anticipation_weight": args.anticipation_weight,
            "opponent_weight": args.opponent_weight,
            "validation_lanes": args.validation_lanes,
            "max_time_steps": args.max_time_steps,
            "balance_chunks": args.balance_chunks,
            "autocast": args.autocast,
            "training_core": args.training_core,
            "validate": args.validate,
            "compact_batches": compact_batches,
            "preencode_observations": args.preencode_observations,
            "location_head_stable": model_config.location_head_stable,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "lr_schedule": schedule,
            "weight_decay": float(optimizer.param_groups[0]["weight_decay"]),
            "timing_weight": args.timing_weight,
            "gate_act_weight": args.gate_act_weight,
            "gate_prior_correction": args.gate_prior_correction,
            "trusted_actions_only": args.trusted_actions_only,
            "delay_neighbor_weight": args.delay_neighbor_weight,
            "max_groups": args.max_groups,
            "preflight_s": round(preflight_s, 3),
            **dataset_metadata,
        }
        print(json.dumps(startup, sort_keys=True), flush=True)
        _write_json_line(log_path, startup)

    def save_checkpoint(next_epoch: int, next_group: int) -> None:
        nonlocal update_step
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            path = output_dir / f"checkpoint-step-{update_step:08d}.pt"
            checkpoint_id = save_actor_critic_checkpoint(
                path,
                policy,
                optimizer=optimizer,
                update_step=update_step,
                training_stage="imitation",
                gamma_per_decision=args.gamma,
                extra={
                    **dataset_metadata,
                    "dropped_legacy_expert_frames": dropped_legacy_expert_frames,
                    "fast_il": args.fast_il,
                    "lane_graph": args.lane_graph,
                    "average_last_epoch": args.average_last_epoch,
                    "average_groups": average.count if average else 0,
                    "running_average": average.state_dict() if average and next_group else None,
                    "next_epoch": next_epoch,
                    "next_group": next_group,
                    "epochs": args.epochs,
                    "max_groups": args.max_groups,
                    "lr_schedule": schedule,
                    "time_steps": args.time_steps,
                    "max_time_steps": args.max_time_steps,
                    "balance_chunks": args.balance_chunks,
                    "compact_batches": compact_batches,
                    "shards_per_rank": args.shards_per_rank,
                    "world_size": world_size,
                    "seed": args.seed,
                    "timing_weight": args.timing_weight,
                    "gate_act_weight": args.gate_act_weight,
                    "gate_prior_correction": args.gate_prior_correction,
                    "trusted_actions_only": args.trusted_actions_only,
                    "delay_neighbor_weight": args.delay_neighbor_weight,
                    "anticipation_weight": args.anticipation_weight,
                    "opponent_weight": args.opponent_weight,
                },
            )
            row = {
                "event": "checkpoint",
                "path": str(path),
                "checkpoint_id": checkpoint_id,
                "update_step": update_step,
                "next_epoch": next_epoch,
                "next_group": next_group,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            _write_json_line(log_path, row)
        if world_size > 1:
            dist.barrier()

    dummy_plan = ShardTrainingPlanV1(summary_path=plans[0].summary_path, units=(plans[0].units[0],))
    chunk_loader = ThreadPoolExecutor(max_workers=1) if args.prefetch_chunks else None
    try:
        for epoch in range(start_epoch, args.epochs):
            groups = epoch_groups(epoch)
            epoch_first_group = start_group if epoch == start_epoch else 0
            if args.average_last_epoch and epoch + 1 == args.epochs:
                average = _EpochAverage(policy, previous_options.get("running_average"), epoch_first_group)
            loaded_groups = _iter_loaded_groups(
                groups, first_group=epoch_first_group, rank=rank, shards_per_rank=args.shards_per_rank,
                dummy_plan=dummy_plan, load_workers=args.load_workers, prefetch=prefetch_shards,
                prefetch_depth=args.prefetch_depth, resident=graph_cache or resident,
            )
            for group_index, global_group, local_plans, dummy, shards, cache_load_s, cache_wait_s in loaded_groups:
                torch.cuda.reset_peak_memory_stats(device)
                group_started = time.perf_counter()
                cached = isinstance(shards[0], PreparedShard)
                if args.stage_shard and not cached:
                    if resident is not None and graph_cache is None:
                        shards = (resident.stage(local_plans[0].summary_path, shards[0], device),)
                    else:
                        shards = (shards[0].stage(device),)
                    if args.validate:
                        _validate_staged_observations(policy, shards[0])
                local_dropped = shards[0].dropped if cached else sum(
                    int(
                        shard.legacy_dropped_expert_mask[
                            shard.descriptors[sequence_index].offset : shard.descriptors[sequence_index].offset
                            + shard.descriptors[sequence_index].length
                        ].sum()
                    )
                    for shard, plan in zip(shards, local_plans, strict=True)
                    for sequence_index in plan.sequence_indices
                )
                group_dropped = local_dropped
                if world_size > 1:
                    dropped_tensor = torch.tensor(local_dropped, device=device, dtype=torch.long)
                    dist.all_reduce(dropped_tensor, op=dist.ReduceOp.SUM)
                    group_dropped = int(dropped_tensor.item())
                dropped_legacy_expert_frames += group_dropped
                batch_size = sum(len(plan.sequence_indices) for plan in local_plans)
                state = policy.initial_state(batch_size, device=device)
                ranges = _chunk_ranges(
                    global_group, args.time_steps, args.max_time_steps, balance=args.balance_chunks,
                )
                group_frames = 0
                computed_frames = 0
                last_stats = None
                if cached:
                    graph_cache.hits += 1
                    chunks = shards[0].chunks
                else:
                    chunks = _training_chunks(
                        shards, local_plans, ranges, device, compact=compact_batches,
                        steps=args.time_steps, dummy=dummy, loader=chunk_loader,
                    )
                    if graph_cache is not None:
                        chunks = graph_cache.prepare(
                            local_plans[0].summary_path, shards[0], policy, chunks, local_dropped,
                        )
                for chunk_index, (sequence, local_frames, keep) in enumerate(chunks):
                    if schedule is not None:
                        for param_group in optimizer.param_groups:
                            param_group["lr"] = _cosine_lr(update_step, **schedule)
                    if keep is not None:
                        state = state.index_select(torch.tensor(keep, device=device))
                    optimizer.zero_grad(set_to_none=True)
                    if graph_cache is not None:
                        state, loss, last_stats, auxiliary = lane_step(graphs, policy, sequence, state, args)
                    else:
                        with torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
                            evaluation = ddp(
                                sequence, state, validate=args.validate, preencode_observations=args.preencode_observations,
                                observations_prevalidated=args.stage_shard and args.validate,
                            )
                            losses = imitation_loss(
                                sequence,
                                evaluation,
                                weights=weights,
                                gate_act_weight=args.gate_act_weight,
                                delay_neighbor_weight=args.delay_neighbor_weight,
                                trusted_actions_only=args.trusted_actions_only,
                                gate_prior_correction=args.gate_prior_correction,
                            )
                            loss, last_stats = _distributed_loss(losses, weights, world_size=world_size)
                            auxiliary = None
                            if args.anticipation_weight:
                                if evaluation.anticipation_logits is None:
                                    raise RuntimeError("训练缺少后续出牌预测")
                                target = future_labels(sequence, policy.horizons)
                                auxiliary = anticipation_loss(evaluation.anticipation_logits, target)
                                loss = loss + args.anticipation_weight * auxiliary
                            if args.opponent_weight:
                                if evaluation.opponent_logits is None:
                                    raise RuntimeError("训练缺少对手预测")
                                targets = opponent_targets(sequence, policy.horizons, policy.opponent_costs)
                                terms = opponent_losses(evaluation.opponent_logits, targets)
                                loss = loss + args.opponent_weight * terms.mean()
                                auxiliary = terms if auxiliary is None else torch.cat((auxiliary.view(1), terms))
                        finite = torch.isfinite(loss).to(torch.int32)
                        if world_size > 1:
                            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                        if not bool(finite.item()):
                            raise FloatingPointError(
                                f"non-finite distributed IL loss at epoch={epoch} group={group_index} chunk={chunk_index}"
                            )
                        loss.backward()
                        state = evaluation.final_state.detach()
                    grad_norm = nn.utils.clip_grad_norm_(ddp.parameters(), args.max_grad_norm)
                    # 图内已经反传，合并检查以减少主机同步，任何异常均阻止本步更新。
                    finite = torch.isfinite(grad_norm)
                    if graph_cache is not None:
                        finite = finite & torch.isfinite(loss)
                    if not bool(finite):
                        raise FloatingPointError(
                            f"训练损失或梯度非有限值，轮次 {epoch} 分片组 {group_index} 时间块 {chunk_index}"
                        )
                    optimizer.step()
                    update_step += 1
                    global_frames = local_frames
                    if world_size > 1:
                        frame_tensor = torch.tensor(local_frames, device=device, dtype=torch.long)
                        dist.all_reduce(frame_tensor, op=dist.ReduceOp.SUM)
                        global_frames = int(frame_tensor.item())
                    computed_frames += sequence.time_steps * sequence.batch_size
                    group_frames += global_frames
                    processed_frames += global_frames
                    if update_step % args.log_every == 0:
                        torch.cuda.synchronize(device)
                        elapsed = time.perf_counter() - run_started
                        rate = (processed_frames - previous_frames) / max(elapsed, 1e-9)
                        progress = processed_frames / max(total_frames, 1)
                        row = {
                            "event": "train",
                            "learning_rate": float(optimizer.param_groups[0]["lr"]),
                            "epoch": epoch,
                            "group": group_index,
                            "chunk": chunk_index,
                            "update_step": update_step,
                            "processed_owner_frames": processed_frames,
                            "progress": round(progress, 8),
                            "owner_frames_s": round(rate, 3),
                            "eta_s": round(
                                max(0.0, total_frames - processed_frames) / max(rate, 1e-9), 3
                            ),
                            "grad_norm": float(grad_norm.detach().cpu()),
                            **_aux_metrics(auxiliary, args),
                            **_loss_metrics(last_stats),
                        }
                        if rank == 0:
                            print(json.dumps(row, sort_keys=True), flush=True)
                            _write_json_line(log_path, row)

                if average:
                    average.update()
                    if group_index + 1 == len(groups):
                        average.apply()
                torch.cuda.synchronize(device)
                group_elapsed_s = time.perf_counter() - group_started
                if group_frames != sum(plan.owner_frames for plan in global_group):
                    raise RuntimeError("训练帧数与原分组计划不符，拒绝保存检查点")
                peak = [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)]
                if world_size > 1:
                    peak_tensor = torch.tensor(peak, device=device, dtype=torch.long)
                    dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
                    peak = peak_tensor.tolist()
                if rank == 0:
                    row = {
                        "event": "group_complete",
                        "resident_bytes": (resident.used if resident else 0) + (graph_cache.used if graph_cache else 0),
                        "host_bytes": graph_cache.host_used if graph_cache else 0,
                        "training_graphs": len(graphs),
                        "resident_hits": graph_cache.hits if graph_cache else (resident.hits if resident else 0),
                        "epoch": epoch,
                        "group": group_index,
                        "groups": len(groups),
                        "update_step": update_step,
                        "owner_frames": group_frames,
                        **({"computed_frames": computed_frames,
                            "padding_frames": computed_frames - group_frames,
                            "compact_batches": compact_batches} if world_size == 1 else {}),
                        "owner_frames_s": round(group_frames / max(group_elapsed_s, 1e-9), 3),
                        "cache_load_s_rank0": round(cache_load_s, 3),
                        "cache_wait_s_rank0": round(cache_wait_s, 3),
                        "group_dropped_legacy_expert_frames": group_dropped,
                        "dropped_legacy_expert_frames": (dropped_legacy_expert_frames),
                        "cuda_peak_allocated_bytes": int(peak[0]),
                        "cuda_peak_reserved_bytes": int(peak[1]),
                        **(_loss_metrics(last_stats) if last_stats is not None else {}),
                    }
                    print(json.dumps(row, sort_keys=True), flush=True)
                    _write_json_line(log_path, row)
                del shards, state
                completed_groups += 1
                pause = completed_groups == args.stop_after_groups
                if pause or (group_index + 1) % args.save_every_groups == 0 or group_index + 1 == len(groups):
                    next_epoch = epoch
                    next_group = group_index + 1
                    if next_group == len(groups):
                        next_epoch += 1
                        next_group = 0
                        if validation_plans:
                            evaluate_checkpoint(epoch, update_step)
                    save_checkpoint(next_epoch, next_group)
                    if pause:
                        return
            start_group = 0
    finally:
        if chunk_loader is not None:
            chunk_loader.shutdown(wait=True)
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
