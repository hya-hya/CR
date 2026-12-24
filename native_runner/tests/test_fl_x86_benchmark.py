"""本机离线满批的协议边界和历史编码路由。"""
import socket
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import arena_runtime, batch_actor, batch_games, reinforcement, train, x86_arena
from native_runner.training.replay252k.skills import EXTRA


def test_local_session_closed():
    with socket.socket(socket.AF_UNIX) as conn:
        client = x86_arena.LocalBatch(conn, {"batch_v": 1}, lambda: None)
        assert client.describe()["batch_v"] == 1
        with pytest.raises(RuntimeError, match="1024"):
            client.create_match({})
        client._disconnect()
        with pytest.raises(RuntimeError, match="关闭"):
            client.confirm_identity()


def test_reject_resource_path(tmp_path):
    pack = tmp_path / "pack.apk"
    with ZipFile(pack, "w") as archive:
        archive.writestr("assets/csv_logic/../../escape", b"[]")
    with pytest.raises(ValueError, match="路径"):
        x86_arena.unpack(pack, tmp_path / "decoded")
    assert not (tmp_path / "escape").exists()


def field_buffers(width, extra):
    return (np.zeros((2 * width, 60), np.int32), np.empty((16, width, 16, 6), np.int32),
            np.empty((2 * width, 158 + extra), np.int32))


def test_index_bounds():
    width = 1024
    decks = np.zeros((width, 2, 8, 3), np.int32)
    buffers = field_buffers(width, EXTRA)
    batch = batch_games.collector().Batch(list(range(width)), ["0"*64]*width,
                                         [-1]*width, decks, [[0, 2, 0, 0]], [], *buffers, 0)
    with pytest.raises(ValueError, match="缺少原始字段"):
        batch.consume_indexed(bytes(127))
    with pytest.raises(ValueError, match="缺少原始字段"):
        batch.consume_indexed(b"\xff"*128)
    with pytest.raises(ValueError, match="分段长度"):
        batch.consume_indexed(bytes(129))


def test_history_dispatch(monkeypatch):
    actor = object.__new__(batch_actor.BatchActor)
    headers = np.zeros((2048, 2), np.int32)
    actor.last_header = headers.copy()
    actor.index_array = np.zeros((2, batch_actor.HISTORY_ROWS), np.int64)
    actor.policies = [None, None]
    actor.device = torch.zeros(1)
    actor.picks = None
    events = []

    def graph(n):
        return SimpleNamespace(replay=lambda: events.append(n))

    actor.graph, actor.partial = graph(1024), graph(512)
    actor.small_history = {128: graph(128), 256: graph(256)}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(synchronize=lambda: None))
    for count in (0, 128, 129, 256, 257, 512, 513):
        headers[2048-count:, 0] += 1
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
        if count <= 512:
            selected = actor.index_array[1, :events[-1]]
            assert len(set(selected)) == events[-1]
            assert set(range(1024-count, 1024)) <= set(selected)
    assert events == [128, 128, 256, 256, 512, 512, 1024]


@pytest.mark.parametrize("flags", [[], ["--arena", "fl16-x86"]])
def test_training_preflight_is_x86_only(monkeypatch, flags):
    calls = []

    def environment(path, *, stack):
        calls.append(path)
        return SimpleNamespace(training_identity={"backend": {"abi": "x86_64"}}), "runtime"

    monkeypatch.setattr(reinforcement, "environment", environment)
    monkeypatch.setattr(train.training_core, "ops", lambda: None)
    monkeypatch.setattr(train.round_games, "preflight", lambda env: None)
    monkeypatch.setattr(sys, "argv", ["train", "--check-arena", *flags])
    train.main()
    assert len(calls) == 1


def test_retired_entry_points():
    with pytest.raises(SystemExit):
        train.argument_parser().parse_args(["--arena", "fl16-offline", "--check-arena"])
    batch = batch_games.collector().Batch
    for old in ("consume", "trace", "arrays", "transfer_rows"):
        assert not hasattr(batch, old)
    assert not hasattr(reinforcement, "run")
    assert not hasattr(batch_games, "cross_update")
    assert not hasattr(train.round_games, "ppo")
    assert not hasattr(train.round_games, "cross")
    assert not hasattr(train.ladder, "play")


@pytest.mark.parametrize("extra", [[], ["--hog26-only", "--refine-from", "parent", "--frozen-hog", "parent"]])
def test_old_reward_training_fails_before_data_or_device(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--data", "missing", "--out", "unused", *extra])
    with pytest.raises(SystemExit):
        train.main()
    assert "旧全卡组和速猪奖励对局已退役" in capsys.readouterr().err


def test_ordinary_indexed_batch_requires_full_width():
    width = 1024
    decks = np.zeros((width, 2, 8, 2), np.int32)
    buffers = field_buffers(width, 0)

    def create(count):
        return batch_games.collector().Batch(list(range(count)), ["0"*64]*count,
                                             [-1]*count, decks, [[0, 2, 0, 0]], [], *buffers, 0)

    with pytest.raises(ValueError, match="1024"):
        create(1023)
    batch = create(width)
    with pytest.raises(TypeError):
        batch.consume_indexed(bytes(128), True)
    with pytest.raises(ValueError, match="分段长度"):
        batch.consume_indexed(bytes(129))


def test_x86_record_dispatch(monkeypatch):
    mock = {"mode": "fl16-x86-benchmark", "sha256": "x"}
    monkeypatch.setattr(x86_arena, "verify", lambda record, runtime: (record, runtime))
    assert arena_runtime.verify_record(mock, "fl16-offline", "x") == (mock, "x")
