"""跨轮分片复用必须逐字节无损，源文件变化时拒绝命中。"""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from native_runner.tests.test_training_v4_fast_cache import _fixture, _pad_il_observation
from native_runner.training.v4 import resident_cache
from native_runner.training.v4 import train_imitation_cache as trainer
from native_runner.training.v4.cache import ILCacheShardV1, assert_il_sequences_exact
from native_runner.training.v4.resident_cache import PackedShard, ResidentCache, pack_tensor


@pytest.fixture(
    params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="无 CUDA 设备"))]
)
def device(request):
    return torch.device(request.param)


def test_exact_storage_boundaries_and_repeated_candidate_rows(device):
    grid = torch.ones((9, 4, 32, 18), dtype=torch.bool)
    grid[1:5, 0, :, :8] = False
    grid[2:, 2, :3] = False
    grid[3:, 3] = False
    grid[-1, 1] = False
    bits = torch.zeros((4, 2, 160), dtype=torch.float16)
    bits[1, 0, :5] = torch.tensor([-0.0, 1.0, -2.0, 0.00000006, 65504.0], dtype=torch.float16)
    cases = [
        grid,
        bits,
        bits.transpose(1, 2),
        torch.empty((4, 0, 7)),
        torch.ones((3, 63), dtype=torch.bool),
        torch.zeros((2, 28), dtype=torch.int64),
        torch.randn(3, 60, generator=torch.Generator().manual_seed(1)),
    ]
    for lo, hi in [(0, 255), (-128, 127), (-129, 32767), (-32768, 32768), (-(2**40), 2**40)]:
        data = torch.zeros((3, 50), dtype=torch.int64)
        data[0, :2] = torch.tensor([lo, hi])
        cases.append(data)
    for source in cases:
        source = source.to(device)
        packed = pack_tensor(source)
        result = packed.unpack()
        assert source.dtype == result.dtype and source.shape == result.shape
        assert packed.nbytes <= source.nbytes
        assert torch.equal(source.contiguous().view(torch.uint8), result.contiguous().view(torch.uint8))
    assert pack_tensor(grid.to(device)).repeated_rows
    assert pack_tensor(bits.to(device)).indices is not None


def _shard(tmp_path: Path):
    plan, fixture = _fixture()
    shard = ILCacheShardV1.__new__(ILCacheShardV1)
    shard.__dict__.update(vars(fixture))
    del shard.load_batch
    shard.observations = _pad_il_observation(shard.observations).to_storage()
    for key in ("sequence_offsets", "active_effect_counts", "relation_edge_counts", "candidate_counts"):
        setattr(shard, key, torch.zeros(10, dtype=torch.long))
    shard.legacy_dropped_expert_mask = torch.zeros(10, dtype=torch.bool)
    shard.path = tmp_path / "shard.zst"
    shard.path.write_bytes(b"trusted")
    shard.summary = {"compressed_sha256": hashlib.sha256(shard.path.read_bytes()).hexdigest()}
    path = tmp_path / "shard.json"
    path.write_text(json.dumps(shard.summary))
    return plan, shard, path


def test_cache_reuses_verified_bytes_and_rejects_changes(tmp_path, monkeypatch, device):
    plan, shard, path = _shard(tmp_path)
    monkeypatch.setattr(resident_cache, "load_il_cache_shard", lambda _: shard)
    resident = ResidentCache(2**20)
    first = resident.stage(path, resident.load(path), device)
    cached = resident.load(path)
    assert isinstance(cached, PackedShard) and resident.used == cached.nbytes
    second = resident.stage(path, cached, device)
    assert resident.hits == 1
    for start in (0, 1, 2):
        kwargs = {"start": start, "time_steps": 3, "device": device, "flat": True, "dummy": False}
        a, n = trainer._masked_chunk((first,), (plan,), **kwargs)
        b, m = trainer._masked_chunk((second,), (plan,), **kwargs)
        assert n == m
        assert_il_sequences_exact(a, b)
    limited = ResidentCache(resident.used - 1)
    limited.stage(path, limited.load(path), device)
    assert limited.used == 0 and limited.load(path) is shard
    path.write_text("{}")
    with pytest.raises(ValueError, match="源文件"):
        resident.load(path)
    path.write_text(json.dumps(shard.summary))
    shard.path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="源文件"):
        resident.load(path)


def test_balanced_chunks_match_exhaustive_optimum_and_preserve_order():
    import random

    rng = random.Random(71)
    groups = [((2, 6, 6, 6, 7, 7, 16), 2, 13), ((1,), 5, 7), ((1, 10), 1, 1)]
    for _ in range(250):
        steps = rng.randint(1, 5)
        lengths = tuple(rng.randint(1, 25) for _ in range(rng.randint(1, 9)))
        groups.append((lengths, steps, rng.randint(steps, 13)))
    for lengths, steps, maximum in groups:
        _assert_balanced_plan(lengths, steps, maximum)


def _assert_balanced_plan(lengths, steps, maximum):
    from functools import lru_cache

    budget = steps * len(lengths)

    def real(start, width):
        return sum(max(0, min(width, n - start)) for n in lengths)

    @lru_cache(None)
    def optimum(i):
        if i == max(lengths):
            return 0, -(budget + 1)
        live = sum(n > i for n in lengths)
        return min(
            (1 + optimum(i + w)[0], max(-real(i, w), optimum(i + w)[1]))
            for w in range(1, 1 + min(maximum, budget // live, max(lengths) - i))
        )

    plan = trainer.ShardTrainingPlanV1(
        Path("test"), (trainer.ReplayUnitV1("one", tuple(range(len(lengths))), lengths),)
    )
    spans = list(trainer._chunk_ranges((plan,), steps, maximum, balance=True))
    assert (len(spans), -min(real(*x) for x in spans)) == optimum(0)
    assert [i for start, width in spans for i in range(start, start + width)] == list(range(max(lengths)))
    for start, width in spans:
        assert 1 <= width <= maximum
        assert sum(n > start for n in lengths) * width <= budget
    assert sum(real(*x) for x in spans) == sum(lengths)


def test_validation_matches_first_read_and_reuse(tmp_path, monkeypatch, device):
    from dataclasses import replace

    from native_runner.tests.test_training_v4_lane_encoder import _lane_model
    from native_runner.training.v4 import training_core

    monkeypatch.setattr(training_core, "training_ops", training_core.training_ops)
    training_core.configure_training_core("cpp")
    torch.manual_seed(71)
    plan, shard, path = _shard(tmp_path)
    plan = replace(plan, summary_path=path)
    module = trainer._DistributedImitationModule(_lane_model(anticipation=True).to(device), fast_il=True)
    monkeypatch.setattr(resident_cache, "load_il_cache_shard", lambda _: shard)
    monkeypatch.setattr(trainer, "load_il_cache_shards", lambda _, workers: (shard,))
    kwargs = {
        "device": device,
        "rank": 0,
        "world_size": 1,
        "time_steps": 3,
        "autocast_dtype": None,
        "compact_batches": True,
        "validation_lanes": 2,
    }
    original = trainer._evaluate_cache(module, [plan], **kwargs)
    resident = ResidentCache(2**20)
    cold = trainer._evaluate_cache(module, [plan], resident=resident, **kwargs)
    hot = trainer._evaluate_cache(module, [plan], resident=resident, **kwargs)
    assert module.training and resident.hits == 1
    assert original["gate_act_frames"] > 0 and original["gate_wait_frames"] > 0
    assert original == cold == hot
