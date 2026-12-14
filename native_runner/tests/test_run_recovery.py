"""单卡训练、文件恢复和 PPO 续训边界。"""

import json
from pathlib import Path

import pytest
import torch

from native_runner.crx_engine.re import ppo_selfplay as ppo
from native_runner.tests.test_training_v4_model import _model
from native_runner.training.v4 import train_imitation_cache as trainer
from native_runner.training.v4.checkpoint import save_actor_critic_checkpoint
from native_runner.training.v4.policy_session import sha256_file
from native_runner.training.v4.run_files import training_lock
from tools.recover_hog26 import recover
from tools.train_hog26 import resume_command


def test_device_without_collectives(monkeypatch):
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    calls = []
    monkeypatch.setattr(trainer.dist, "init_process_group", lambda **kw: calls.append(kw))
    assert trainer._training_device(1) == (0, 1, torch.device("cuda:0"))
    assert not calls
    with pytest.raises(RuntimeError):
        trainer._training_device(2)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(trainer.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(trainer.dist, "get_world_size", lambda: 2)
    assert trainer._training_device(2) == (1, 2, torch.device("cuda:1"))
    assert calls == [{"backend": "nccl", "device_id": devices[-1]}]


def test_recover_preserves_interrupted_log_and_checks_identity(tmp_path):
    source, destination = tmp_path / "train", tmp_path / "next"
    source.mkdir()
    index = tmp_path / "index.json"
    index.write_text("{}")
    train = source / "train_tags.txt"
    train.write_text("a\n")
    validation = tmp_path / "validation.txt"
    validation.write_text("b\n")
    command = ["python", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
               "--module", "trainer", "--index", str(index), "--output-dir", str(source),
               "--train-tags", str(train), "--validation-tags", str(validation)]
    (source / "command.json").write_text(json.dumps(command))
    model = _model()
    path = source / "checkpoint-step-00000012.pt"
    checkpoint_id = save_actor_critic_checkpoint(
        path, model, optimizer=torch.optim.AdamW(model.parameters()), update_step=12,
        training_stage="imitation", gamma_per_decision=0.99,
        extra=dict(next_epoch=0, next_group=1, cache_indexes=[str(index)],
                   cache_index_sha256={str(index): sha256_file(index)},
                   train_tags_sha256=sha256_file(train), validation_tags_sha256=sha256_file(validation)))
    row = dict(event="checkpoint", checkpoint_id=checkpoint_id, update_step=12,
               path=str(path), next_epoch=0, next_group=1)
    log = source / "train-metrics.jsonl"
    original = json.dumps(row) + '\n{"event":"train"}\n{"event":'
    log.write_text(original)
    with training_lock(source), pytest.raises(RuntimeError, match="正在使用"):
        recover(source, destination)
    validation.write_text("c\n")
    with pytest.raises(ValueError, match="划分"):
        recover(source, destination)
    assert not destination.exists()
    validation.write_text("b\n")
    assert recover(source, destination)["update_step"] == 12
    assert log.read_text() == original
    assert sha256_file(destination / path.name) == sha256_file(path)
    local = ["python", "-m", *json.loads((destination / "command.json").read_text())[6:]]
    assert resume_command(destination, local, {"a"})[-1] == str(destination / path.name)
    with pytest.raises(ValueError, match="新输出"):
        recover(source, destination)


def test_ppo_resume_restores_rng_step_and_rejects_runtime_change(tmp_path):
    from types import SimpleNamespace

    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    path = tmp_path / "ppo-step-00000002.pt"
    with pytest.raises(ValueError, match="没有"):
        ppo._checkpoint_source(tmp_path, path, True)
    save_actor_critic_checkpoint(path, model, optimizer=optimizer, update_step=2,
                                 training_stage="ppo-selfplay", gamma_per_decision=0.99,
                                 gae_lambda=0.95, extra={"runtime_sha256": "a"*64})
    sample = torch.rand(4)
    with pytest.raises(ValueError, match="训练记录"):
        ppo._checkpoint_source(tmp_path, path, False)
    assert ppo._checkpoint_source(tmp_path, path, True) == path
    args = SimpleNamespace(runtime_sha256="b"*64, lr=1e-5, weight_decay=0.01, gamma=0.99, gae_lambda=0.95)
    with pytest.raises(ValueError, match="指纹"):
        ppo._restore_training(path, model, optimizer, args)
    args.runtime_sha256 = "a"*64
    assert ppo._restore_training(path, model, optimizer, args) == 2
    torch.testing.assert_close(torch.rand(4), sample)
