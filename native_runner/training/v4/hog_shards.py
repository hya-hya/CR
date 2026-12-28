"""速猪单侧专家轨迹的动作时序、视角转换与缓存分片写入。"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from native_runner.contracts import ActionV1

from .cache import (
    IL_CACHE_SHARD_SCHEMA, IL_CACHE_SUMMARY_SCHEMA, ILCacheSequenceDescriptorV1, _CONTAINER_HEADER,
    _CONTAINER_MAGIC, _atomic_write, _atomic_write_json, _canonical_json, _flatten_record, _pack_opponent_memory,
    _pad_dynamic_observation, _result_metadata, _sha256, concatenate_tensor_records,
)
from .expert import TimedExpertActionV4
from .imitation import IL_TIME_FIELDS

DATASET = Path(os.environ.get("IL_ROOT", "/data/IL_Replay"))
EXEC_AGE = 20
ISSUE_BEFORE_DUE = 3
EXPERT_TIMING = "baked-issue-v1"
SPELL_BASE = 28000000
GRID_W, GRID_H, FIELD_W, FIELD_H = 18, 32, 18000, 32000


def baked_issue_tick(source_tick: int, *, spell_or_ability: bool) -> int:
    """与烘焙命令的 t2 口径一致，源法术和技能拍包含效果延迟。"""
    return source_tick - ISSUE_BEFORE_DUE - (EXEC_AGE if spell_or_ability else 0)


def issue_timed_actions(actions: Sequence[TimedExpertActionV4]) -> tuple[TimedExpertActionV4, ...]:
    """把源回放动作转换到输入下发拍，保留原始动作身份与位置。"""
    return tuple(
        dataclasses.replace(
            item,
            source_tick=baked_issue_tick(
                item.source_tick, spell_or_ability=item.action.card_id is None or item.action.card_id >= SPELL_BASE,
            ),
        )
        for item in actions
    )


@dataclass
class HogLaneResult:
    """write_il_cache_shard 兼容的结果对象（单 lane + 显式 owner）。"""
    replay_tag: str
    owner: int
    sequence: Any = None
    completed: bool = False
    failure_reason: str | None = None
    first_untrusted_tick: int | None = None
    simulated_end_tick: int = 0
    source_end_tick: int = 0
    expert_action_count: int = 0
    executed_expert_action_count: int = 0
    winner_matches: bool | None = None
    crowns_match: bool | None = None
    decision_frame_count: int = 0
    retryable: bool = False  # 死世界/起步 EIO 等重跑可救的瞬断

    @property
    def retained_frame_count(self):
        """_result_metadata 兼容：单 lane 的保留帧数=决策帧数。"""
        return self.decision_frame_count

    @property
    def sequences(self):
        """_result_metadata 兼容：retained_frame_count 走 sequences[0]。"""
        return (self.sequence,) if self.sequence is not None else None


class _NoHand(Exception):
    pass


def _swap_episode(ep):
    """episode_config 的 owner 索引字段 0↔1 对调（hog_owner=1 观测面用）。

    帧经阵营翻转后 owner0=真实 owner1——inner env 与 tensorizer 的
    deck/form/tower/omit/name 全部以帧内 owner 索引，必须同步换位，
    否则 _episode_form_mask 等校验拿错侧卡组。"""
    tags = dict(ep.tags)
    swap = {}
    for key, val in tags.items():
        if key.startswith("deck0"):
            swap["deck1" + key[5:]] = val
        elif key.startswith("deck1"):
            swap["deck0" + key[5:]] = val
        elif key.startswith("tower_troop0"):
            swap["tower_troop1" + key[12:]] = val
        elif key.startswith("tower_troop1"):
            swap["tower_troop0" + key[12:]] = val
        elif key.startswith("owner0"):
            swap["owner1" + key[6:]] = val
        elif key.startswith("owner1"):
            swap["owner0" + key[6:]] = val
    tags.update(swap)
    return dataclasses.replace(ep, deck0=ep.deck1, deck1=ep.deck0,
                               tags=tags)


def _flip_action(action: ActionV1) -> ActionV1:
    """专家动作 → actor0 视角（hog_owner=1 时与 观测翻转同构 180°）。"""
    tgt = action.target_grid
    sub = action.subcell_offset
    return dataclasses.replace(
        action, owner=0,
        target_grid=((GRID_W - 1 - tgt[0], GRID_H - 1 - tgt[1])
                     if tgt is not None else None),
        subcell_offset=((-sub[0], -sub[1]) if sub is not None else None))


def _lane_window(window, hog_owner, raw):
    """hog 侧专家窗 → actor0 视角 + 实际 handIndex 重写。"""
    out = []
    hand = []
    for p in (raw.get("players") or ()):
        if p.get("owner") is not None and int(p["owner"]) == hog_owner:
            hand = p.get("hand") or []
    slot_of = {}
    for c in hand:
        try:
            slot_of[int(c.get("cardId") or 0)] = int(c.get("handIndex"))
        except Exception:
            continue
    for timed in window:
        a = timed.action
        if a.kind.name == "PLAY_CARD":
            hs = slot_of.get(int(a.card_id or -1))
            if hs is None:
                raise _NoHand(f"card {a.card_id} 不在决策拍手牌")
            a = dataclasses.replace(a, hand_slot=hs)
        if hog_owner == 1:
            a = _flip_action(a)
        out.append(dataclasses.replace(timed, action=a))
    return tuple(out)


def write_hog_shard(destination, results, *, shard_id, contract,
                    compression_level=-5):
    """write_il_cache_shard 的 hog 单 lane 变体：owner 取 result.owner。"""
    import zstandard
    from safetensors.torch import save as save_safetensors

    sequences, descriptors = [], []
    offset = 0
    for result in results:
        seq = result.sequence
        if seq is None:
            continue
        seq.validate()
        if seq.batch_size != 1:
            raise ValueError("batch-size-one required")
        descriptors.append(ILCacheSequenceDescriptorV1(
            sequence_id=seq.sequence_id,
            replay_tag=result.replay_tag,
            owner=int(result.owner),
            offset=offset,
            length=seq.time_steps,
            natural_time=seq.natural_time,
            gate_loss_mask_present=seq.gate_loss_mask is not None,
            value_loss_mask_present=seq.value_loss_mask is not None))
        sequences.append(seq)
        offset += seq.time_steps
    if not sequences:
        return None

    observations = tuple(o for s in sequences for o in s.observations)
    ae_counts = tuple(int(o.active_effects.mask.shape[1]) for o in observations)
    re_counts = tuple(int(o.relation_edges.mask.shape[1]) for o in observations)
    ca_counts = tuple(int(o.candidates.mask.shape[1]) for o in observations)
    ae_cap, re_cap, ca_cap = max(ae_counts), max(re_counts), max(ca_counts)
    packed_obs = concatenate_tensor_records(tuple(
        _pad_dynamic_observation(o, active_effect_count=ae_cap,
                                 relation_edge_count=re_cap,
                                 candidate_count=ca_cap)
        for o in observations))
    packed_act = concatenate_tensor_records(
        tuple(a for s in sequences for a in s.actions))
    packed_obs = packed_obs.to_storage("cpu", float_dtype=torch.float16)

    tensors = {}
    _flatten_record(packed_obs, prefix="observations", destination=tensors)
    _flatten_record(packed_act, prefix="actions", destination=tensors)
    for name in IL_TIME_FIELDS:
        tensors[name] = torch.cat(
            [s.valid_mask if (v := getattr(s, name)) is None else v
             for s in sequences], dim=0).contiguous()
    _pack_opponent_memory(tensors, sequences)
    tensors["sequence_offsets"] = torch.tensor(
        [d.offset for d in descriptors] + [offset], dtype=torch.long)
    for name, counts in (("active_effect_counts", ae_counts),
                         ("relation_edge_counts", re_counts),
                         ("candidate_counts", ca_counts)):
        tensors[name] = torch.tensor(counts, dtype=torch.int32)
    for name, tensor in tensors.items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"tensor {name} 含非有限值")

    manifest = {
        "schema": IL_CACHE_SHARD_SCHEMA,
        "shard_id": str(shard_id),
        "contract": dict(contract),
        "sequences": [dataclasses.asdict(d) for d in descriptors],
        "results": [_result_metadata(r) for r in results],
        "owner_frames": offset,
        "match_decision_frames": offset,
        "dynamic_capacities": {"active_effects": ae_cap,
                               "relation_edges": re_cap,
                               "candidates": ca_cap},
        "tensor_count": len(tensors)}
    mp = _canonical_json(manifest)
    container = (_CONTAINER_HEADER.pack(_CONTAINER_MAGIC, len(mp)) + mp
                 + save_safetensors(tensors))
    compressed = zstandard.ZstdCompressor(
        level=compression_level, threads=1).compress(container)

    data_path = Path(destination)
    summary = {
        "schema": IL_CACHE_SUMMARY_SCHEMA,
        "shard_schema": IL_CACHE_SHARD_SCHEMA,
        "shard_id": str(shard_id),
        "data_file": data_path.name,
        "compressed_sha256": _sha256(compressed),
        "container_sha256": _sha256(container),
        "compressed_bytes": len(compressed),
        "container_bytes": len(container),
        "compression_ratio": round(len(container) / max(1, len(compressed)), 6),
        "replay_results": len(results),
        "sequences": len(sequences),
        "owner_frames": offset,
        "match_decision_frames": offset,
        "completed_replays": sum(r.completed for r in results),
        "failed_replays": sum(not r.completed for r in results),
        "zero_frame_failures": sum(
            not r.completed and r.decision_frame_count == 0 for r in results),
        "winner_comparable_replays": sum(r.winner_matches is not None
                                        for r in results),
        "winner_mismatches": sum(r.winner_matches is False for r in results),
        "crowns_comparable_replays": sum(r.crowns_match is not None
                                        for r in results),
        "crowns_mismatches": sum(r.crowns_match is False for r in results),
        "expert_actions": sum(r.expert_action_count for r in results),
        "executed_expert_actions": sum(r.executed_expert_action_count
                                       for r in results),
        "decision_frames": sum(r.decision_frame_count for r in results)}
    _atomic_write(data_path, compressed)
    _atomic_write_json(data_path.with_suffix(".json"), summary)
    summary["summary_file"] = data_path.with_suffix(".json").name
    return summary
