"""单卡全量训练的有界分片缓存。使用可逆的整数压缩和稀疏存储，不改训练精度。"""

from __future__ import annotations

import hashlib
import json
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .cache import ILCacheShardV1, _record_tensor_items, _restore_record, load_il_cache_shard
from .imitation import IL_TIME_FIELDS
from .tensors import ActionSequenceV4, UniversalSemanticBatchV4


@dataclass(frozen=True, slots=True)
class PackedTensor:
    shape: torch.Size
    dtype: torch.dtype
    data: Tensor
    indices: Tensor | None = None
    repeated_rows: bool = False

    @property
    def nbytes(self) -> int:
        return self.data.nbytes + (0 if self.indices is None else self.indices.nbytes)

    def unpack(self) -> Tensor:
        if self.indices is None:
            return self.data.to(self.dtype)
        if self.repeated_rows:
            return self.data.index_select(0, self.indices.flatten()).view(self.shape)
        restored = self.data.new_zeros(self.shape.numel())
        restored.index_copy_(0, self.indices.long(), self.data)
        if self.dtype == torch.float16:
            restored = restored.view(torch.float16)
        return restored.to(self.dtype).view(self.shape)


def pack_tensor(tensor: Tensor) -> PackedTensor:
    shape, dtype = tensor.shape, tensor.dtype
    if not tensor.numel() or tensor.numel() >= 2**31 or tensor.numel() < len(tensor) * 6:
        return PackedTensor(shape, dtype, tensor)
    if tensor.ndim == 4 and dtype == torch.bool:
        # 每个候选保留落点掩码发生变化的行。独立累计后再偏移，保证跨候选不串行。
        rows = tensor.flatten(2)
        keep = torch.ones(rows.shape[:2], dtype=torch.bool, device=tensor.device)
        keep[1:] = (rows[1:] != rows[:-1]).any(-1)
        offsets = keep.cumsum(0, dtype=torch.int32)
        offsets = offsets + offsets[-1].cumsum(0, dtype=torch.int32) - offsets[-1] - 1
        packed = PackedTensor(shape, dtype, rows.transpose(0, 1)[keep.T], offsets, True)
        return packed if packed.nbytes < tensor.nbytes else PackedTensor(shape, dtype, tensor)
    if dtype == torch.int64:
        lowest, highest = torch.aminmax(tensor)
        lo, hi = int(lowest), int(highest)
        for smaller in (torch.uint8, torch.int8, torch.int16, torch.int32):
            info = torch.iinfo(smaller)
            if info.min <= lo and hi <= info.max:
                tensor = tensor.to(smaller)
                break
    if tensor.numel() >= len(tensor) * 24:
        # 半精度按比特判断，保留负零。其余浮点类型直接密集存储。
        flat = tensor.contiguous().view(-1)
        if dtype == torch.float16:
            flat = flat.view(torch.int16)
        if not flat.is_floating_point():
            indices = flat.nonzero().flatten()
            if indices.numel() * (4 + flat.element_size()) < tensor.nbytes:
                return PackedTensor(shape, dtype, flat.index_select(0, indices), indices.int())
    return PackedTensor(shape, dtype, tensor)


@dataclass(slots=True)
class PackedShard:
    metadata: ILCacheShardV1
    fields: dict[str, PackedTensor]

    @classmethod
    def create(cls, shard: ILCacheShardV1) -> PackedShard:
        data = {}
        meta = copy(shard)
        for name in ("observations", "actions"):
            for key, tensor in _record_tensor_items(getattr(shard, name), prefix=name):
                data[key] = pack_tensor(tensor)
            delattr(meta, name)
        # 主机审计张量来自匿名文件映射，复制小字段以释放整片映射。
        for name in (
            "sequence_offsets",
            "active_effect_counts",
            "relation_edge_counts",
            "candidate_counts",
            "legacy_dropped_expert_mask",
        ):
            setattr(meta, name, getattr(meta, name).clone())
        return cls(meta, data)

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.fields.values()) + sum(
            value.nbytes for k in (*IL_TIME_FIELDS, "opponent_memory")
            if (value := getattr(self.metadata, k, None)) is not None
        )

    def unpack(self) -> ILCacheShardV1:
        shard = copy(self.metadata)
        tensors = {key: item.unpack() for key, item in self.fields.items()}
        shard.observations = _restore_record(UniversalSemanticBatchV4, prefix="observations", tensors=tensors)
        shard.actions = _restore_record(ActionSequenceV4, prefix="actions", tensors=tensors)
        return shard


class ResidentCache:
    """仅复用本进程已校验的缓存。预读线程核验源文件，主训练流负责压缩与还原。"""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self.hits = 0
        self._entries: dict[Path, PackedShard] = {}

    def load(self, path: Path) -> ILCacheShardV1 | PackedShard:
        cached = self._entries.get(path)
        if cached is None:
            return load_il_cache_shard(path)
        meta = cached.metadata
        if (
            json.loads(path.read_text(encoding="utf-8")) != meta.summary
            or hashlib.sha256(meta.path.read_bytes()).hexdigest() != meta.summary["compressed_sha256"]
        ):
            raise ValueError("常驻的训练分片与源文件不一致")
        return cached

    def stage(self, path: Path, loaded: ILCacheShardV1 | PackedShard, device: torch.device) -> ILCacheShardV1:
        if isinstance(loaded, PackedShard):
            self.hits += 1
            return loaded.unpack()
        staged = loaded.stage(device)
        if self.used < self.limit and path not in self._entries:
            packed = PackedShard.create(staged)
            size = packed.nbytes
            if self.used + size <= self.limit:
                # 对压缩过的字段做首次完整回读检查。
                same = []
                for name in ("observations", "actions"):
                    for key, tensor in _record_tensor_items(getattr(staged, name), prefix=name):
                        record = packed.fields[key]
                        if record.data is not tensor:
                            restored = record.unpack()
                            same.append(
                                (restored.contiguous().view(torch.uint8) == tensor.contiguous().view(torch.uint8)).all()
                            )
                if same and not torch.stack(same).all():
                    raise RuntimeError("分片压缩后未能逐字节还原")
                self._entries[path] = packed
                self.used += size
        return staged
