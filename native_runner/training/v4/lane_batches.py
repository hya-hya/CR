"""把通过校验的单动作速猪批次整理成训练用的连续存储。所有地址均为批内地址。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from .cache import load_il_cache_shard
from .decoding import ShadowCandidateLegality
from .forecast import future_labels
from .opponent import opponent_targets
from .lane_encoder import (
    _approach,
    _candidate_features,
    _geometry,
    _history_features,
    _lane_weights,
    _recent,
    _river,
    _scalar_features,
)
from .tensors import GATE_ACT, TARGET_GRID

# 固定区依次为塔、我方手牌和对手手牌，其后是可稀疏化的实体组。
FIXED_WIDTHS = (6, 8, 9)
FIXED_ROWS = sum(FIXED_WIDTHS)


class Capacity(NamedTuple):
    frames: int
    units: int
    events: int
    edges: int
    acts: int


# 分桶只影响补齐开销。超出最大桶的块保留原大小，交由动态图计算。
BUCKETS = (
    Capacity(1920, 12288, 5120, 49152, 96),
    Capacity(1920, 20480, 9216, 61440, 144),
    Capacity(1920, 28672, 14336, 69632, 160),
)


def bucket(size: Capacity) -> Capacity:
    for cap in BUCKETS:
        if all(n <= m for n, m in zip(size, cap)):
            return cap
    return size


@dataclass(slots=True)
class LaneBatch:
    data: Tensor
    layout: dict[str, tuple[int, int, torch.dtype, torch.Size]]
    capacity: Capacity
    time_steps: int
    batch_size: int

    def inputs(self) -> dict[str, Tensor]:
        return {k: t.long() if t.dtype == torch.int32 else t for k, t in self.views().items()}

    def views(self) -> dict[str, Tensor]:
        return {
            k: self.data[start:end].view(dtype).view(shape) for k, (start, end, dtype, shape) in self.layout.items()
        }


def pack(fields: dict[str, Tensor], capacity: Capacity, steps: int, lanes: int) -> LaneBatch:
    """按原位宽打包，按八字节对齐，整个时间块只需一次设备拷贝。"""
    layout = {}
    offset = 0
    pieces = []
    for key, value in fields.items():
        part = value.contiguous().view(torch.uint8).flatten()
        layout[key] = (offset, offset + part.numel(), value.dtype, value.shape)
        pieces.append(part)
        offset += part.numel()
        if offset % 8:
            pieces.append(part.new_zeros(-offset % 8))
            offset += -offset % 8
    return LaneBatch(torch.cat(pieces), layout, capacity, steps, lanes)


def _pad(x: Tensor, rows: int, fill=0) -> Tensor:
    if len(x) == rows:
        return x
    if len(x) > rows:
        raise ValueError("训练批次超出容量，禁止截断")
    return torch.cat((x, x.new_full((rows - len(x), *x.shape[1:]), fill)))


def _sparse(mask: Tensor) -> Tensor:
    return mask.flatten().nonzero().flatten()


def _select(x: Tensor, index: Tensor) -> Tensor:
    return x.flatten(0, 1).index_select(0, index)


def validate_lane_shard(policy, shard) -> None:
    """特化路径的假设逐片核验。通用训练器仍可处理双动作和动态效果。"""
    b, a = shard.observations, shard.actions
    c, g = b.candidates, b.groups
    if (
        b.active_effects.mask.shape[1]
        or c.mask.shape[1] != 6
        or g.mask.shape[1] != 48
        or (b.towers.mask.shape[1], b.own_cards.mask.shape[1], b.opponent_cards.mask.shape[1]) != FIXED_WIDTHS
        or (c.source_group_index >= 0).any()
        or (c.source_child_index >= 0).any()
    ):
        raise ValueError("当前速猪训练仅支持固定布局、无动态效果和无实体来源的候选")
    a.validate(policy.config, candidate_count=c.mask.shape[1])
    if (a.micro_action_count > 1).any():
        raise ValueError("速猪分片包含双动作，请使用通用训练器")
    act = a.gate == GATE_ACT
    chosen = policy._resolve_candidate_indices(b, a)[:, :1].clamp_min(0)
    if (act & ~ShadowCandidateLegality.initial_mask(c).gather(1, chosen).squeeze(1)).any():
        raise ValueError("专家出牌不合法")
    grid = c.target_mode.gather(1, chosen).squeeze(1) == TARGET_GRID
    target = a.target_cell[:, 0]
    placement = c.placement.flatten(2).gather(1, chosen.unsqueeze(-1).expand(-1, 1, c.placement.shape[-2:].numel()))
    allowed = placement.squeeze(1).gather(1, target.clamp_min(0)[:, None]).squeeze(1)
    if (act & ((grid & ~allowed) | (grid != (target >= 0)))).any():
        raise ValueError("专家落点不合法")


@torch.no_grad()
def prepare_batch(policy, sequence, *, storage_dtype=torch.float32) -> LaneBatch:
    """在原始时间窗内计算所有无梯度的标签和几何量，再分开整理有效行。"""
    sequence.validate()
    if sequence.episode_start[1:].any():
        raise ValueError("速猪批次包含局中重置，请使用通用训练器")
    b, a = sequence.observations.flat, sequence.actions.flat
    t, g, e, r, c = b.towers, b.groups, b.events, b.relation_edges, b.candidates
    group = _sparse(g.mask)
    child = _sparse(g.child_mask)
    event = _sparse(e.mask)
    edge = _sparse(r.mask)
    act = _sparse(a.gate == GATE_ACT)
    cap = bucket(Capacity(b.batch_size, max(len(group), len(child)), len(event), len(edge), max(len(act), 1)))
    data = {}

    def add(name, x, rows=cap.frames, fill=0):
        # 整数均为已核验的词表编号、布尔标记或块内地址，无原始 64 位 UID。
        if x.dtype == torch.long:
            x = x.int()
        data[name] = _pad(x, rows, fill)

    for name in ("episode_start", "valid_mask", "gate_loss_mask", "value_loss_mask", "returns"):
        x = getattr(sequence, name)
        add(name, (x if x is not None else sequence.valid_mask).flatten())
    add("labels", future_labels(sequence, policy.horizons).flatten(0, 1), fill=-1)
    if policy.config.opponent_prediction:
        targets = opponent_targets(sequence, policy.horizons, policy.opponent_costs)
        for key, value in targets._asdict().items():
            add("opponent_" + key, value, fill=-1)
    add("gate", a.gate)
    add("gate_allowed", ShadowCandidateLegality.initial_mask(c).any(-1))
    add("act", act, cap.acts)
    add("act_mask", torch.ones_like(act, dtype=torch.bool), cap.acts)
    selected = c.index_select(act)
    actions = a.index_select(act)
    chosen = (selected.uid == actions.candidate_uid[:, :1]) & selected.mask
    index = chosen.long().argmax(1)
    target = actions.target_cell[:, 0]
    delay = actions.delay_offset_bin[:, 0]
    shadow = ShadowCandidateLegality(selected, policy.config)
    shadow.apply(torch.ones_like(index, dtype=torch.bool), index, target, delay, step=0, fixed_shape=True)
    remaining = shadow.candidate_mask()
    add("remaining", remaining, cap.acts)
    add("shadow", shadow.shadow_features(step=1, legal=remaining), cap.acts)
    add("index", index, cap.acts)
    add("target", target, cap.acts, -1)
    add("delay", delay, cap.acts)
    add("legal", ShadowCandidateLegality.initial_mask(selected), cap.acts)
    cells = selected.placement.flatten(2)
    add("placement", cells.gather(1, index[:, None, None].expand(-1, 1, cells.shape[2])).squeeze(1), cap.acts)
    add("planes", b.explicit_spatial_planes.index_select(0, act).to(storage_dtype), cap.acts)
    add("xy", torch.cat((t.position, g.position), 1).index_select(0, act), cap.acts)
    add("tower_mask", t.mask)
    add("tower_ids", torch.stack((t.tower_type, t.tower_troop_type, t.owner_type), -1))
    add("tower", torch.cat((t.features, _geometry(t.position)), -1))
    cards = (b.own_cards, b.opponent_cards)
    for name in ("card_vocab_id", "runtime_form", "mask"):
        add("cards_" + name, torch.cat([getattr(x, name) for x in cards], 1))
    add(
        "card_features",
        torch.cat([torch.cat((x.role_bits.float(), x.runtime_features), -1) for x in cards], 1).to(storage_dtype),
    )

    # 子体所属组与行号不一定相同。保留原组号，按批内地址汇总。
    group_width = g.mask.shape[1]
    child_dest = (child // g.child_mask.shape[1]) * group_width + _select(g.child_group_index, child)
    add("child_valid", torch.ones_like(child, dtype=torch.bool), cap.units)
    add("child_ids", torch.stack([_select(x, child) for x in (g.child_archetype_id, g.child_type)], -1), cap.units)
    features = _select(g.child_features, child)
    add("child_features", features.to(storage_dtype), cap.units)
    add(
        "child_extra",
        torch.cat(
            (_recent(features), _select(g.child_extent, child) / 32, _select(g.child_radius, child)[:, None] / 9), -1
        ),
        cap.units,
    )
    add("group_mask", g.mask)
    add("group_valid", torch.ones_like(group, dtype=torch.bool), cap.units)
    add(
        "group_ids",
        torch.stack(
            [_select(x, group) for x in (g.source_card_vocab_id, g.group_type, g.owner_type, g.runtime_form)], -1
        ),
        cap.units,
    )
    features = _select(g.features, group)
    pos = _select(g.position, group)
    add("group_features", torch.cat((features, _geometry(pos), _river(pos), _approach(pos, features)), -1), cap.units)
    add("lane", _lane_weights(b))

    prefix = b.global_token_count - group_width
    # 塔与卡仍按行排列，组只保留实际存在的行。指向缺失组的引用保持零值语义。
    base = cap.frames * prefix
    positions = torch.full((cap.frames * group_width,), -1, device=group.device, dtype=torch.long)
    positions[group] = torch.arange(len(group), device=group.device) + base
    fixed = torch.arange(base, device=group.device).reshape(cap.frames, prefix)
    remap = torch.cat((fixed, positions.view(cap.frames, group_width)), 1).flatten()
    padding = torch.arange(cap.units - len(group), device=group.device) + cap.frames * group_width
    add("group_dest", torch.cat((group, padding)), cap.units)
    padding = torch.arange(cap.units - len(child), device=child.device)
    add("child_dest", torch.cat((positions[child_dest] - base, padding)), cap.units)
    offset = (edge // r.mask.shape[1]) * b.global_token_count
    add(
        "edges",
        torch.stack(
            (
                remap[_select(r.source, edge) + offset],
                remap[_select(r.target, edge) + offset],
                _select(r.relation_type, edge),
            ),
            -1,
        ),
        cap.edges,
    )
    add("edge_valid", torch.ones_like(edge, dtype=torch.bool), cap.edges)
    row = event // e.mask.shape[1]
    add("event_row", row, cap.events)
    add("event_valid", torch.ones_like(event, dtype=torch.bool), cap.events)
    add(
        "event_ids",
        torch.stack(
            [_select(x, event) for x in (e.event_type, e.owner_type, e.source_form, e.source_card_vocab_id)], -1
        ),
        cap.events,
    )
    add("event_features", _select(e.features, event), cap.events)
    for name, ref, base in (("event_source", e.source_group_index, prefix), ("event_target", e.target_token_index, 0)):
        src = _select(ref, event)
        add(name, torch.where(src >= 0, remap[row * b.global_token_count + base + src], -1), cap.events, -1)

    prev = b.previous_action
    add(
        "prev_ids",
        torch.stack(
            (prev.visible_card_vocab_id, prev.effective_card_vocab_id, prev.effective_form, prev.ability_vocab_id), -1
        ),
    )
    add("prev_mask", prev.action_mask)
    add("history", _history_features(prev, policy.config.board_width))
    add("scalar", _scalar_features(b, policy.lane_encoder.price_levels))
    add(
        "candidate_ids",
        torch.stack((c.visible_card_vocab_id, c.effective_card_vocab_id, c.effective_form, c.ability_vocab_id), -1),
    )
    add("candidate_mask", c.mask)
    add("own_row", c.own_card_row, fill=-1)
    add("candidate", _candidate_features(c))
    return pack(data, cap, sequence.time_steps, sequence.batch_size)


@dataclass(slots=True)
class PreparedShard:
    path: Path
    summary: dict
    chunks: list[tuple[LaneBatch, int, list[int] | None]]
    dropped: int


def host_limit_bytes():
    """解压、文件映射和桌面程序需要保留主机内存。无法估计余量时不启用主机缓存。"""
    try:
        info = Path("/proc/meminfo").read_text()
        available = next(int(line.split()[1]) * 1024 for line in info.splitlines() if line.startswith("MemAvailable:"))
    except (OSError, ValueError, StopIteration):
        return 0
    return min(24 * 2**30, max(0, available - 16 * 2**30) // 2)


class LaneCache:
    """时间窗由每片的轨迹长度确定，轮间只变换分片顺序。缓存限本次进程。"""

    def __init__(self, limit, host_limit):
        self.limit = limit
        self.host_limit = host_limit
        self.used = self.host_used = self.hits = 0
        self.entries = {}

    def load(self, path):
        cached = self.entries.get(path)
        if cached is None:
            return load_il_cache_shard(path)
        if (
            json.loads(path.read_text(encoding="utf-8")) != cached.summary
            or hashlib.sha256(cached.path.read_bytes()).hexdigest() != cached.summary["compressed_sha256"]
        ):
            raise ValueError("已整理的训练分片与源文件不一致")
        return cached

    def prepare(self, path, shard, policy, chunks, dropped):
        validate_lane_shard(policy, shard)
        # 只对来自 FP16 的字段恢复原存储位宽，不压低单精度分片的精度。
        obs = shard.observations
        half = all(
            x.dtype == torch.float16
            for x in (
                obs.own_cards.runtime_features,
                obs.opponent_cards.runtime_features,
                obs.groups.child_features,
                obs.explicit_spatial_planes,
            )
        )
        dtype = torch.float16 if half else torch.float32
        result = [(prepare_batch(policy, s, storage_dtype=dtype), frames, keep) for s, frames, keep in chunks]
        size = sum(batch.data.nbytes for batch, _, _ in result)
        if self.used + size <= self.limit:
            self.used += size
            stored = result
        elif self.host_used + size <= self.host_limit:
            self.host_used += size
            stored = [(replace(batch, data=batch.data.cpu()), frames, keep) for batch, frames, keep in result]
        else:
            return result
        self.entries[path] = PreparedShard(shard.path, shard.summary, stored, dropped)
        return result
