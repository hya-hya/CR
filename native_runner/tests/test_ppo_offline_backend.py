"""离线后端契约与训练入口回归；测试后端不是游戏引擎。"""

from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
import sys

import pytest

from fl_royale.tools.engine_profiles import V16
from native_runner.crx_engine.re import ppo_selfplay
from native_runner.native_types import RunnerError
from native_runner.training.v4.offline_backend import open_offline_backend


class FixtureBackend:
    def __init__(self):
        self.description = {
            "protocol": "cr-offline-ppo-v1", "engine_version": "16.635.1",
            "abi": "arm64-v8a", "engine_sha256": V16.libg_sha256,
            "content_sha256": "c" * 64, "backend_sha256": "b" * 64,
            "offline_only": True, "synchronous_steps": True, "owners": [0, 1],
        }
        self.matches = []
        self.closed = False
        self.verified = True

    def describe(self):
        return self.description

    def create_match(self, match):
        self.matches.append(match)
        return {"tick": 0}

    def step(self, ticks):
        pass

    def observe(self):
        return {}

    def observe_atomic(self):
        return {}

    def queue_hand_action_at(self, action, **kwargs):
        pass

    def queue_ability_action_at(self, action, **kwargs):
        pass

    def verify_training_result(self):
        return self.verified


@pytest.fixture
def backend(monkeypatch):
    native = FixtureBackend()

    @contextmanager
    def factory():
        try:
            yield native
        finally:
            native.closed = True

    module = ModuleType("_test_ppo_offline_backend")
    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return native, module.__name__ + ":factory"


def test_validated_backend_starts_matches_and_pins_identity(backend):
    native, spec = backend
    with open_offline_backend(spec) as handle:
        assert handle.create_match(121) == {"tick": 0}
        assert handle.create_match(122) == {"tick": 0}
        assert handle.verify_training_result() is None
        copy = handle.identity
        copy["owners"].clear()
        assert handle.identity["owners"] == [0, 1]
        native.description["content_sha256"] = "d" * 64
        with pytest.raises(RunnerError, match="身份发生变化"):
            handle.create_match(123)
    assert native.matches == [121, 122]
    assert native.closed


@pytest.mark.parametrize("field,value", [
    ("engine_sha256", "e" * 64), ("engine_version", "16.635.7"),
    ("offline_only", False), ("synchronous_steps", False),
    ("owners", [1]), ("owners", [False, True]), ("abi", []),
    ("backend_sha256", "invalid"),
])
def test_preflight_rejects_mismatch_and_closes(backend, field, value):
    native, spec = backend
    native.description[field] = value
    with pytest.raises(RunnerError), open_offline_backend(spec):
        pytest.fail("不应通过预检")
    assert native.closed
    assert not native.matches


def test_unverified_match_is_not_accepted(backend):
    native, spec = backend
    with open_offline_backend(spec) as handle:
        native.verified = False
        with pytest.raises(RunnerError, match="未确认本局训练结果"):
            handle.verify_training_result()


def test_cli_routes_single_backend_through_training_entrypoint(backend, monkeypatch, tmp_path):
    native, spec = backend
    out = tmp_path / "training"
    ckpt = tmp_path / "model.pt"
    ckpt.touch()
    calls = []

    def train(args, baseline, ckpt_source, *, offline_native):
        assert args.out == out
        assert Path(ckpt_source) == ckpt
        assert baseline == offline_native.identity
        assert offline_native.create_match("mock") == {"tick": 0}
        calls.append(baseline["sha256"])
        return 0

    monkeypatch.setattr(ppo_selfplay, "_train", train)
    argv = ["--offline-backend", spec, "--checkpoint", str(ckpt), "--out", str(out)]
    with pytest.raises(SystemExit) as refused:
        ppo_selfplay.main([*argv, "--workers", "2"])
    assert refused.value.code == 2 and not out.exists()
    assert ppo_selfplay.main(argv) == 0
    assert len(calls) == 1 and native.matches == ["mock"] and native.closed


def test_cli_missing_backend_refuses_before_creating_output(tmp_path):
    out = tmp_path / "training"
    with pytest.raises(RunnerError, match="无法加载本地离线后端"):
        ppo_selfplay.main(["--offline-backend", "_does_not_exist_:factory",
                           "--checkpoint", "unused.pt", "--out", str(out)])
    assert not out.exists()


def test_adapter_runs_two_sided_battle_env(backend, monkeypatch):
    from native_runner.contracts import ActionV1
    from native_runner.tests.test_battle_env import FakeNativeEnv, _make_env, _reset

    native, spec = backend
    dynamics = FakeNativeEnv(initial_entity=False)
    for operation in ("create_match", "observe", "observe_atomic", "step",
                      "queue_hand_action_at"):
        monkeypatch.setattr(native, operation, getattr(dynamics, operation))

    def finish(state, _start, _end):
        state.update(ended=True, winner=0)

    dynamics.step_mutators.append(finish)
    with open_offline_backend(spec) as handle:
        env, _ = _make_env(handle)
        before, _ = _reset(env, seed=765)
        action = {i: (ActionV1.wait(i, ticks=5),) for i in (0, 1)}
        after, _, terminated, _, _ = env.step(action, record_trace=False)
        assert dynamics.create_calls == 1
        assert dynamics._last_match.seed == 765
        assert set(after) == {0, 1}
        assert before[0].tick < after[0].tick == after[1].tick
        assert terminated["__all__"]
        assert after[0].terminal.winner == after[1].terminal.winner == 0
        handle.verify_training_result()

