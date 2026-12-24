"""端上策略时钟、逐局随机数、对手配额与原生建局绑定。"""

from collections import Counter

import numpy as np
import pytest

from fl_royale.hog26_deck import DECK, FORMS, STRIDE, TEACHER_FIRST
from fl_royale.reward_match import OPPONENTS, TeacherDraws, match_config, match_digest, opponent_for, score_summary
from fl_royale.training import training_plan, verify


def test_java_random_keeps_world_state_after_reordering():
    draws = TeacherDraws([1, 99, 123])
    first = draws.take([2, 0, 1])
    # java.util.Random(1L) 的前八个 nextFloat。
    np.testing.assert_array_equal(
        first[1] * 2**24, [12262101, 1685660, 6880014, 6835705, 3484876, 607928, 5582065, 11053957]
    )
    second = draws.take([0, 2])
    for index, seed in enumerate([1, 123]):
        solo = TeacherDraws([seed])
        solo.take([0])
        np.testing.assert_array_equal(second[index], solo.take([0])[0])
    assert (STRIDE, TEACHER_FIRST) == (5, 90)


def test_deck_rotation_and_match_evidence():
    plan = training_plan(15432)
    games = []
    for i, (seed, side) in enumerate(plan):
        name = opponent_for(i)
        match = match_config(seed, side, name)
        assert getattr(match, f"deck{side}") == DECK
        assert getattr(match, f"deck{side}_form_availability") == FORMS
        assert getattr(match, f"deck{1 - side}") == OPPONENTS[name][0]
        games.append(
            {
                "seed": seed,
                "generation": i + 1,
                "student_owner": side,
                "opponent": name,
                "ticks": 6111,
                "terminal_tick": 6111,
                "winner": side,
                "result_raw": side,
                "result": "win",
                "reward": 1,
                "match_sha256": match_digest(seed, side, name),
                "rejected": [],
            }
        )
    assert verify(games, plan) == Counter(win=1024)
    for start in range(0, 1024, 32):
        scores = score_summary(games[start : start + 32])
        for name, score in scores.items():
            assert score["wins"] == (16 if name == "hog26" else 4)
            assert score["by_owner"][0] == score["by_owner"][1]
            assert 0 < score["wilson95"][0] < 1
    games[0]["match_sha256"] = match_digest(*plan[0], "xbow")
    with pytest.raises(ValueError):
        verify(games, plan)


def test_phone_evaluation_accepts_only_the_seeded_mirror_games_on_the_phone_side():
    plan = training_plan(27001, evaluation=True)
    games = [
        {
            "seed": seed,
            "generation": i + 1,
            "student_owner": owner,
            "opponent": "hog26",
            "ticks": 6111,
            "terminal_tick": 6111,
            "winner": None,
            "result_raw": -1,
            "result": "draw",
            "reward": 0,
            "match_sha256": match_digest(seed, owner, "hog26"),
            "rejected": [],
        }
        for i, (seed, owner) in enumerate(plan)
    ]
    assert verify(games, plan, evaluation=True) == Counter(draw=1024)
    with pytest.raises(ValueError):
        verify(games, plan)
    games[-1]["student_owner"] = 0
    with pytest.raises(ValueError):
        verify(games, plan, evaluation=True)


def test_measured_phone_timing_binds_deck_order_and_uses_separate_policy_delays():
    from fl_royale.phone_timing import execution_floors, validate

    human_deck = [*DECK[:3], *reversed(DECK[3:])]
    calibration = {
        "schema": "fl16-phone-command-timing.v1",
        "apk_sha256": "a" * 64,
        "log_sha256": "b" * 64,
        "human_deck": human_deck,
        "student": {"terminal_tick": 4017, "execution_floor_counts": {"2": 25, "3": 14}},
        "teacher": {"terminal_tick": 4085, "execution_floor_counts": {"4": 16, "5": 29, "6": 1}},
    }
    validate(calibration)
    assert match_config(123, 1, "hog26", phone_timing=calibration).deck0 == tuple(human_deck)
    assert match_config(123, 0, "hog26", phone_timing=calibration).deck1 == tuple(human_deck)
    assert match_digest(123, 1, "hog26", phone_timing=calibration) != match_digest(123, 1, "hog26")
    student, teacher = execution_floors(calibration, 123)
    assert set(student) == {2, 3}
    assert set(teacher) == {4, 5, 6}
    np.testing.assert_array_equal(execution_floors(calibration, 123), (student, teacher))


def test_phone_score_follows_weight_not_round_or_candidate():
    from fl_royale.tools.verify_reward_policy import scored_rounds

    rows = [
        {"round": 1, "scored_sha": "old", "candidate": "phone", "wins": 600},
        {"round": 2, "scored_sha": "phone", "wins": 480},
        {"round": 3, "scored_sha": "phone", "wins": 490, "by_opponent": {"hog26": {}}},
    ]
    assert scored_rounds(rows, "phone") == [
        {"round": 2, "wins": 480},
        {"round": 3, "wins": 490, "by_opponent": {"hog26": {}}},
    ]
    assert not scored_rounds(rows, "unplayed")


def test_only_device_windows_can_request_actions():
    from fl_royale.reward_audit import empty_side, verify_audit

    def side(card, tick):
        return dict(empty_side(), requests=[tick], queued=[[tick, tick + 1, card]], plays=[[tick + 1, tick, card]])

    towers = [100] * 6
    student = side(DECK[0], 130)
    teacher = side(OPPONENTS["xbow"][0][0], 90)
    audit = {"max_hp": towers, "tower_hp": [[0, towers]], "sides": [student, teacher]}
    game = {"student_owner": 0, "terminal_tick": 500, "crowns": [0, 0], "opponent": "xbow", "audit": audit}
    verify_audit(game)
    for bad in (
        [side(DECK[0], 131), teacher],
        [side(DECK[0], 125), teacher],
        [student, side(DECK[0], 90)],
        [student, side(OPPONENTS["xbow"][0][0], 85)],
    ):
        with pytest.raises(ValueError, match="原生回执"):
            verify_audit(dict(game, audit=dict(audit, sides=bad)))


@pytest.mark.parametrize("delay,expected", [(0, 2), (1, 2), (2, 2), (4, 4), (19, 19)])
def test_native_deadline_keeps_later_model_choice(delay, expected):
    from fl_royale.training import scheduled_action
    from native_runner.contracts import ActionKind, ActionV1, TargetKind

    for action in (
        ActionV1(
            owner=0,
            kind=ActionKind.PLAY_CARD,
            hand_slot=1,
            target_kind=TargetKind.GRID,
            target_grid=(5, 12),
            execute_offset_ticks=delay,
            next_decision_ticks=5,
        ),
        ActionV1(
            owner=1,
            kind=ActionKind.ACTIVATE_ABILITY,
            source_entity=55,
            ability_id="Musketeer_hero_Ability",
            execute_offset_ticks=delay,
            next_decision_ticks=5,
        ),
    ):
        queued = scheduled_action(action)
        assert (queued.execute_offset_ticks, queued.next_decision_ticks) == (expected, 1)
        assert action.execute_offset_ticks == delay and action.next_decision_ticks == 5
    assert scheduled_action(ActionV1.wait(0, ticks=5)) == ActionV1.wait(0, ticks=1)
