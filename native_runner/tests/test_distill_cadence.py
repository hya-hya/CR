"""验证蒸馏的逐局拍数和公平观测缓存。"""
import pytest

from native_runner.battle_env import BattleEnvV1
from native_runner.contracts import EventV1, frozen_mapping
from native_runner.training.v4.distill_cadence import verify_windows
from fl_royale.on_device.python.replay_policy import _legal_mask


def test_distillation_windows():
    verify_windows(150, {"wait": 1}, 20)
    verify_windows(151, {"wait": 1, "no_legal_card": 1}, 20)
    verify_windows(6000, {"wait": 260, "card": 33, "cast": 1}, 20)
    verify_windows(6080, {"wait": 294}, 20)
    for count, stride in [(293, 20), (295, 20), (294, 115), (52, 115), (294.0, 20)]:
        with pytest.raises(ValueError):
            verify_windows(6000, {"wait": count}, stride)


def test_cached_masks_are_read_only_and_distinct():
    grid = [[False] * 18 for _ in range(32)]
    grid[0][1] = True
    a = frozen_mapping({"row_major": grid})
    grid[0][:2] = [True, False]
    b = frozen_mapping({"row_major": grid})
    assert _legal_mask(a) is _legal_mask(a)
    assert _legal_mask(a).nonzero()[0].tolist() == [1]
    assert _legal_mask(b).nonzero()[0].tolist() == [0]
    with pytest.raises(ValueError):
        _legal_mask(a)[0] = True
    with pytest.raises(ValueError, match="形状"):
        _legal_mask(frozen_mapping({"row_major": [[False, True]]}))


def test_visible_events_follow_original_queue():
    env = BattleEnvV1(ruleset_id="a" * 64, event_limit=3, event_window_ticks=2)
    for tick, data in enumerate([{}, {"private_to": 0}, {"oracle_only": True}, {"private_to": 1}, {}]):
        env._append_event(EventV1(tick, "test", data=data))
        for owner in (0, 1):
            expected = tuple(e for e in env._events if e.tick >= tick-2 and env._event_visible_to(e, owner))
            assert env._events_for(owner, tick) == expected
    env._reset_observation_state()
    assert not env._events_for(0, 0) and not env._events_for(1, 0)
