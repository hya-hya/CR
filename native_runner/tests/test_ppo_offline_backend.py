"""离线原生后端的身份校验和对局契约。"""

import pytest

from fl_royale.tools.engine_profiles import V16
from native_runner.native_types import RunnerError
from native_runner.training.v4.offline_backend import _PinnedOfflineBackend


class FixtureBackend:
    def __init__(self):
        self.description = {
            "protocol": "cr-offline-ppo-v1", "engine_version": "16.635.1",
            "abi": "arm64-v8a", "engine_sha256": V16.libg_sha256,
            "content_sha256": "c" * 64, "backend_sha256": "b" * 64,
            "offline_only": True, "synchronous_steps": True, "owners": [0, 1],
        }
        self.matches = []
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
def backend():
    return FixtureBackend()


def test_validated_backend_starts_matches_and_pins_identity(backend):
    handle = _PinnedOfflineBackend(backend)
    assert handle.create_match(121) == {"tick": 0}
    assert handle.create_match(122) == {"tick": 0}
    assert handle.verify_training_result() is None
    copy = handle.identity
    copy["owners"].clear()
    assert handle.identity["owners"] == [0, 1]
    backend.description["content_sha256"] = "d" * 64
    with pytest.raises(RunnerError, match="身份发生变化"):
        handle.create_match(123)
    assert backend.matches == [121, 122]


@pytest.mark.parametrize("field,value", [
    ("engine_sha256", "e" * 64), ("engine_version", "16.635.7"),
    ("offline_only", False), ("synchronous_steps", False),
    ("owners", [1]), ("owners", [False, True]), ("abi", []),
    ("backend_sha256", "invalid"),
])
def test_preflight_rejects_identity_mismatch(backend, field, value):
    backend.description[field] = value
    with pytest.raises(RunnerError):
        _PinnedOfflineBackend(backend)
    assert not backend.matches


def test_unverified_match_is_not_accepted(backend):
    handle = _PinnedOfflineBackend(backend)
    backend.verified = False
    with pytest.raises(RunnerError, match="未确认本局训练结果"):
        handle.verify_training_result()


def test_adapter_runs_two_sided_battle_env(backend, monkeypatch):
    from native_runner.contracts import ActionV1
    from native_runner.tests.test_battle_env import FakeNativeEnv, _make_env, _reset

    dynamics = FakeNativeEnv(initial_entity=False)
    for operation in ("create_match", "observe", "observe_atomic", "step",
                      "queue_hand_action_at"):
        monkeypatch.setattr(backend, operation, getattr(dynamics, operation))

    def finish(state, _start, _end):
        state.update(ended=True, winner=0)

    dynamics.step_mutators.append(finish)
    handle = _PinnedOfflineBackend(backend)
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

