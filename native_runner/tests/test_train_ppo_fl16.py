"""离线训练入口的累计轮数、原配方和单连接就绪检查。"""

from unittest.mock import MagicMock

import pytest

from native_runner.training.v4 import run_files
from tools import gpu_training
from tools import ppo_fl16_common as device
from tools import train_ppo_fl16 as train


def test_repeat(tmp_path, monkeypatch):
    base = tmp_path / "base.pt"
    base.touch()
    monkeypatch.setattr(train, "default_checkpoint", lambda: base)

    def options(*args):
        return train.training_options(train._arguments(["--out", str(tmp_path), *args]))

    first = options("--rounds", "2")
    assert "--resume" not in first and first[first.index("--updates") + 1] == "2"
    with pytest.raises(ValueError, match="没有可恢复"):
        options("--resume")
    (tmp_path / "ppo_metrics.jsonl").touch()
    with pytest.raises(ValueError, match="已有训练记录"):
        options()
    recipe = {
        "schema": "offline-ppo-selfplay.v1",
        "sampling": {},
        "epochs": 3,
        "matches_per_update": 1,
        "lane_microbatch_size": 1,
        "weight_decay": 0.01,
        "seed": 11,
        "ppo": {"target_kl": 0.02, "gamma": 0.99, "gae_lambda": 0.95, "entropy_coefficient": 0.01, "clip_range": 0.2},
    }

    def read(path, *, step, stage):
        assert step == 2 and stage == "ppo-selfplay"
        return {"extra": {"recipe": recipe, "base_checkpoint": str(base)}}

    monkeypatch.setattr(run_files, "read_training_checkpoint", read)
    for step in (2, 1):
        (tmp_path / f"ppo-step-{step:08d}.pt").touch()
    for flags, expected in [(("--rounds", "2"), "4"), ((), "6"), (("--resume", "--updates", "5"), "5")]:
        result = options(*flags)
        assert "--resume" in result
        for key, value in [("--updates", expected), ("--matches-per-update", "1"), ("--ppo-epochs", "3")]:
            assert result[result.index(key) + 1] == value
    for flags in [("--rounds", "0"), ("--updates", "2"), ("--seed", "7")]:
        with pytest.raises(ValueError):
            options(*flags)
    with pytest.raises(SystemExit):
        options("--rounds", "1", "--updates", "4")
    assert gpu_training._output_arg(["tools.train_ppo_fl16", "--out=run"]) == "run"


@pytest.mark.parametrize("timeout", [True, False])
def test_ready_uses_one_connection(monkeypatch, timeout):
    create = MagicMock()
    monkeypatch.setattr(device.socket, "create_connection", create)
    monkeypatch.setattr(device.time, "sleep", lambda _: None)
    conn = create.return_value.__enter__.return_value
    read = conn.makefile.return_value.__enter__.return_value.readline
    read.side_effect = [b'{"ok":true,"ready":false}\n', TimeoutError() if timeout else b'{"ok":true,"ready":true}\n', b'{"ok":true}\n']
    if timeout:
        with pytest.raises(TimeoutError, match="停止重连"):
            device._wait_ready(1234, 5)
    else:
        device._wait_ready(1234, 5)
    create.assert_called_once()
    assert conn.sendall.call_count == (2 if timeout else 3)
    if not timeout:
        conn.sendall.assert_called_with(b"describe\n")


def test_startup_retries_only_unstable_files(monkeypatch):
    create = MagicMock()
    monkeypatch.setattr(device.socket, "create_connection", create)
    monkeypatch.setattr(device.time, "sleep", lambda _: None)
    conn = create.return_value.__enter__.return_value
    ready = b'{"ok":true,"ready":true}\n'
    unstable = '{"ok":false,"error":"无法读取引擎、桥或资源文件"}\n'.encode()
    read = conn.makefile.return_value.__enter__.return_value.readline
    read.side_effect = [ready, unstable, ready, b'{"ok":true}\n']
    device._wait_ready(1234, 5)
    assert create.call_count == 2
    read.side_effect = [ready, b'{"ok":false,"error":"invalid"}\n']
    with pytest.raises(RuntimeError, match="拒绝启动核验"):
        device._wait_ready(1234, 5)
    assert create.call_count == 3


def test_cleanup_only_abandoned_writes(tmp_path):
    suffix = "a" * 32 + ".tmp"
    abandoned = [".ppo-step-00000001.pt." + suffix, ".ppo-audit-" + suffix]
    keep = ["ppo-step-00000001.pt", "ppo_metrics.jsonl", "ppo_audit.json", ".ppo-audit-other.tmp"]
    for name in abandoned + keep:
        (tmp_path / name).touch()
    link = tmp_path / (".ppo-step-00000002.pt." + suffix)
    link.symlink_to(tmp_path / keep[0])
    with run_files.training_lock(tmp_path), pytest.raises(RuntimeError):
        train._clean_temporary_files(tmp_path)
    assert all((tmp_path / name).exists() for name in abandoned)
    train._clean_temporary_files(tmp_path)
    assert all((tmp_path / name).exists() for name in keep) and link.is_symlink()
    assert not any((tmp_path / name).exists() for name in abandoned)


@pytest.mark.parametrize("running", [False, True])
def test_device_session_preserves_existing_runtime(tmp_path, monkeypatch, running):
    monkeypatch.setattr(device, "ROOT", tmp_path)
    monkeypatch.setattr(device, "_select_serial", lambda serial: "local")
    monkeypatch.setattr(device, "check_apk", lambda apk: {"probe_sha256": "a" * 64})
    monkeypatch.setattr(device, "_check_installed", lambda *args: None)
    monkeypatch.setattr(device, "_wait_ready", lambda *args: None)
    monkeypatch.setenv("FL16_PPO_PORT", "7000")
    calls = []

    def adb(serial, *args, **kwargs):
        calls.append(args)
        if args[:2] == ("shell", "pidof"):
            return "123" if running else ""
        if args[:2] == ("forward", "tcp:0"):
            return "8000"
        return ""

    monkeypatch.setattr(device, "_adb", adb)
    args = train._arguments(["--out", str(tmp_path)])
    with device.training_device(args, tmp_path / "traces"):
        assert device.os.environ["FL16_PPO_PORT"] == "8000"
    assert device.os.environ["FL16_PPO_PORT"] == "7000"
    active = "com.supercell.clashroyale.GameApp" if running else device.LAUNCHER
    assert [row[-1] for row in calls if row[:3] == ("shell", "am", "start")] == [f"{device.PACKAGE}/{active}"]
    assert ("forward", "--remove", "tcp:8000") in calls
    assert (("shell", "am", "force-stop", device.PACKAGE) in calls) == (not running)
