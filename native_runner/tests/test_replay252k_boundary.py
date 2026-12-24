"""博弈前断点不能写入已选轮权重，恢复时核对分区和权重。"""

from types import SimpleNamespace

import pytest
import torch

from native_runner.training.replay252k import boundary


def test_stage_rejects_changed_inputs_and_incomplete_file(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", torch.set_rng_state)
    models = [torch.nn.Linear(4, 2) for _ in range(3)]
    for name in ("train", "dev", "test", "hog26_train"):
        (tmp_path / (name + ".txt")).write_text(name)
    args = SimpleNamespace(out=tmp_path, pause_before_arena=True, resume_before_arena=None, seed=71)
    key = boundary.identity(args, tmp_path, "parent", {}, ["卡"], 1)
    assert key["version"] == 6 and key["arena_games"] == 1024 and key["target"] == 1
    assert key["sources"]["training_core.cpp"] == boundary.fingerprint(boundary.SOURCE)
    for header in boundary.HEADERS:
        assert key["sources"][header.name] == boundary.fingerprint(header)
    assert "cpp_loader.py" in key["sources"]
    boundary.save(tmp_path, key, *models, {"tasks": torch.ones(1)}, {"games": 1})
    assert not any((tmp_path / name).exists() for name in ("best.pt", "test.json", "selection.json"))
    with pytest.raises(FileExistsError):
        boundary.save(tmp_path, key, *models, {}, {})
    expected = torch.rand(3)
    args.pause_before_arena, args.resume_before_arena = False, tmp_path
    restored = [torch.nn.Linear(4, 2) for _ in range(3)]
    stats, counts = boundary.load(tmp_path, boundary.identity(args, tmp_path, "parent", {}, ["卡"], 1), *restored)
    assert counts["games"] == 1 and stats["tasks"].item() == 1
    torch.testing.assert_close(torch.rand(3), expected)
    for a, b in zip(models, restored):
        torch.testing.assert_close(a.state_dict(), b.state_dict())
    (tmp_path / "train.txt").write_text("分区变化")
    with pytest.raises(ValueError, match="摘要"):
        boundary.load(tmp_path, boundary.identity(args, tmp_path, "parent", {}, ["卡"], 1), *restored)
    (tmp_path / "pending-arena.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="摘要"):
        boundary.load(tmp_path, key, *restored)
