"""全量训练的基准选择、独立后端隔离与终局核验。"""

import json
from types import SimpleNamespace

import pytest

from memreader import runtime_identity as ri
from native_runner.contracts import content_hash
from native_runner.training.replay252k import arena_runtime as ar
from native_runner.training.replay252k import reinforcement as rl
from native_runner.training.v4.offline_backend import _validated_identity
from native_runner.training.v4.offline_backend_fl16 import PACKAGE, RUNTIME_FINGERPRINT, V16


@pytest.fixture
def reference(tmp_path, monkeypatch):
    value = {
        "version": 1,
        "package": ri.PACKAGE,
        "abi": ri.ABI,
        "kernel": "test",
        "machine": "x86_64",
        "engine_sha256": ri.ENGINE_16_635_1_SHA256,
        "content_sha256": "1" * 64,
        "apk_sha256": dict.fromkeys(
            ("base.apk", "split_config.x86_64.apk", "split_install_time_asset_pack.apk"), "2" * 64
        ),
        "android_sha256": dict.fromkeys((*ri._RUNTIME_LIBS, *ri._BUILD_PROPS), "3" * 64),
    }
    value["sha256"] = ri._digest(value)
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(ar, "DEFAULT", path)
    monkeypatch.delenv("CR_INTL_RUNTIME_MANIFEST", raising=False)
    return value


def test_explicit_manifest_never_falls_back(reference, monkeypatch, tmp_path):
    assert ar.baseline() == reference
    other = tmp_path / "other.json"
    monkeypatch.setenv("CR_INTL_RUNTIME_MANIFEST", str(other))
    with pytest.raises(ValueError, match="缺少"):
        ar.baseline()
    other.write_text(json.dumps(dict(reference, kernel="changed")))
    with pytest.raises(ValueError, match="无效"):
        ar.baseline()


def test_intl_keeps_layout_guard(reference, tmp_path):
    with pytest.raises(TypeError):
        rl.environment(tmp_path, stack=None, offline=False)
    with pytest.raises(ValueError, match="布局不兼容"):
        ar.verify_record(reference, "intl", reference["sha256"])


def test_offline_identity_and_terminal(reference):
    backend = _validated_identity(
        {
            "protocol": "cr-offline-ppo-v1",
            "engine_version": "16.635.1",
            "abi": "arm64-v8a",
            "package": PACKAGE,
            "engine_sha256": V16.libg_sha256,
            "content_sha256": V16.scdb_sha256,
            "backend_sha256": "4" * 64,
            "fingerprint_sha256": RUNTIME_FINGERPRINT,
            "offline_only": True,
            "synchronous_steps": True,
            "owners": [0, 1],
        }
    )
    record = {
        "mode": "fl16-offline",
        "live_reference": reference,
        "backend": backend,
        "apk_sha256": "5" * 64,
        "exact_match": False,
    }
    runtime = content_hash(record)
    record["sha256"] = runtime
    ar.verify_record(record, "fl16-offline", runtime)
    with pytest.raises(ValueError):
        ar.verify_record(record, "intl", runtime)
    with pytest.raises(ValueError):
        ar.verify_record(dict(record, exact_match=True), "fl16-offline", runtime)
    native = SimpleNamespace(offline_selfplay=True, identity=backend, verify_training_result=lambda: None)
    env = SimpleNamespace(training_identity=record, native=native)
    assert rl.verified_result(env, runtime)
    assert not rl.verified_result(env, "a" * 64)
    native.verify_training_result = lambda: False
    assert not rl.verified_result(env, runtime)
    native.verify_training_result = lambda: None
    native.identity = dict(backend, package="other")
    assert not rl.verified_result(env, runtime)


def test_trace_integrity(tmp_path):
    import hashlib

    out = tmp_path / "run"
    path = tmp_path / "run.arena/traces/42-aaaaaaaaaaaa.jsonl.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test")
    game = {
        "seed": 42,
        "ticks": 500,
        "native": {
            "seed": 42,
            "terminal_tick": 500,
            "trace": path.name,
            "trace_sha256": hashlib.sha256(b"test").hexdigest(),
        },
    }
    ar.verify_trace(out, game)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        ar.verify_trace(out, game)
    with pytest.raises(ValueError, match="终局拍"):
        ar.verify_trace(out, dict(game, ticks=501))


def test_x86_adb_requires_one_authorized_device(monkeypatch):
    devices = ["first device", "other unauthorized"]
    monkeypatch.setattr(ar, "_adb", lambda *_: "\n".join(devices))
    assert ar._select_serial(None) == "first"
    with pytest.raises(RuntimeError, match="未授权"):
        ar._select_serial("other")
    devices.append("second device")
    with pytest.raises(RuntimeError, match="唯一"):
        ar._select_serial(None)
    assert ar._select_serial("second") == "second"
