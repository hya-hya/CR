"""师生普通牌必须经原生执行核验。双方事件各看本人的私有窗口。"""

from types import SimpleNamespace as NS

import pytest

from fl_royale.hog26_deck import DECK
from fl_royale.reward_audit import ABILITY, BattleAudit, empty_side, summarize, verify_abilities, verify_audit
from native_runner.contracts import ActionKind


def observation(tick, *, damage=0, events=(), rejected=None):
    towers = tuple(
        NS(entity_id=i, owner=i // 3, max_hitpoints=100, hitpoints=100 - (damage if i == 4 else 0)) for i in range(6)
    )
    return {
        i: NS(
            tick=tick,
            towers=towers,
            truncated=False,
            events=events + ((rejected,) if rejected and i == rejected.owner else ()),
        )
        for i in (0, 1)
    }


def test_private_and_public():
    audit = BattleAudit()
    for tick in range(131):
        audit.observe(observation(tick))
    audit.request(130, {i: (NS(kind=ActionKind.PLAY_CARD),) for i in (0, 1)})
    queued = tuple(
        NS(
            owner=i,
            tick=130,
            event_type="card_form_command_queued",
            card_id=DECK[i],
            data={"expected_execution_tick": 131},
        )
        for i in (0, 1)
    )
    events = queued + tuple(
        NS(
            owner=i,
            tick=131,
            event_type="action_executed",
            card_id=DECK[i],
            position=(500, 31500),
            data={"kind": "play_card", "requested_tick": 130},
        )
        for i in (0, 1)
    )
    audit.observe(observation(131, events=events))
    audit.request(130, {0: (NS(kind=ActionKind.ACTIVATE_ABILITY, ability_id=ABILITY, source_entity=30),)})
    queued_cast = NS(
        owner=0,
        tick=130,
        entity_id=30,
        event_type="ability_command_queued",
        data={"ability_id": ABILITY, "expected_execution_tick": 132, "attestation_deadline_tick": 172},
    )
    cast = NS(
        owner=0,
        tick=132,
        entity_id=30,
        event_type="action_executed",
        card_id=None,
        data={
            "kind": "activate_ability",
            "ability_id": ABILITY,
            "requested_tick": 130,
            "expected_execution_tick": 132,
            "observed_execution_tick": 132,
            "fair_ability_activation_exact": True,
            "ability_execution_evidence": ("charge_consumed",),
        },
    )
    events = (*events, queued_cast)
    audit.observe(observation(132, damage=100, events=(*events, cast)))
    row = {"audit": audit.report(), "opponent": "hog26", "student_owner": 1, "terminal_tick": 132, "crowns": [1, 0]}
    verify_audit(row)
    summary = summarize([row])
    assert summary["teacher"]["ability_executed"] == 1 and not summary["student"]["ability_executed"]
    assert audit.sides[0]["targets"] == [558]
    assert summary["student"]["first_tick_median"] == 131
    assert summary["teacher"]["executed"] == summary["student"]["executed"] == 1
    assert summary["student"]["tower_losses"][0] == {"games": 1, "median_tick": 132}
    assert summary["teacher"]["tower_losses"][0]["games"] == 0
    reject = NS(owner=0, tick=133, event_type="action_rejected", card_id=DECK[0], data={"requested_tick": 132})
    audit.observe(observation(133, damage=100, events=(*events, cast), rejected=reject))
    assert summarize([row])["teacher"]["rejected"] == 1
    with pytest.raises(ValueError, match="拒绝"):
        verify_audit(row)


def test_only_native_queue_receipt_after_terminal_can_explain_an_unplayed_card():
    def side(card):
        return {
            **empty_side(),
            "requests": [130],
            "queued": [[130, 131, card]],
            "plays": [[131, 130, card]],
            "rejected": [],
        }

    teacher = side(DECK[1])
    teacher["requests"].append(135)
    teacher["queued"].append([135, 138, DECK[2]])
    hp = [100] * 6
    row = {
        "audit": {"sides": [side(DECK[0]), teacher], "max_hp": hp, "tower_hp": [[0, hp]]},
        "student_owner": 0,
        "terminal_tick": 136,
        "opponent": "hog26",
        "crowns": [0, 0],
    }
    verify_audit(row)
    summary = summarize([row])["teacher"]
    assert (summary["requests"], summary["executed"], summary["due_after_terminal"]) == (2, 1, 1)
    teacher["queued"].pop()
    with pytest.raises(ValueError, match="回执"):
        verify_audit(row)
    teacher["queued"].append([135, 136, DECK[2]])
    with pytest.raises(ValueError, match="回执"):
        verify_audit(row)
    teacher["plays"].append([136, 135, DECK[3]])
    with pytest.raises(ValueError, match="回执"):
        verify_audit(row)
    teacher["plays"][-1][2] = DECK[2]
    verify_audit(row)


def test_gaps_and_tower_mismatch():
    audit = BattleAudit()
    audit.observe(observation(130))
    with pytest.raises(ValueError, match="拍号"):
        audit.observe(observation(132))
    obs = observation(130)
    obs[1].towers = obs[1].towers[:-1]
    with pytest.raises(ValueError, match="六塔"):
        BattleAudit().observe(obs)
    obs = observation(130)
    obs[1].truncated = True
    with pytest.raises(ValueError, match="截断"):
        BattleAudit().observe(obs)


def test_skill_confirmation_requires_matching_controller_and_deadline():
    side = dict(empty_side(), ability_requests=[[140, 31]], ability_queued=[[140, 31, 141, 181]])
    verify_abilities(side, 180)
    with pytest.raises(ValueError, match="入队"):
        verify_abilities(dict(side, ability_queued=[[140, 31, 141, 9999]]), 200)
    with pytest.raises(ValueError, match="没有回执"):
        verify_abilities(side, 181)
    side["ability_unattested"] = [[140, 31, 141, 181, "ability_runtime_has_no_execution_edge"]]
    verify_abilities(side, 200)
    confirmed = [140, 31, 141, 143, ["cooldown_started"]]
    with pytest.raises(ValueError, match="证据"):
        verify_abilities(dict(side, ability_executed=[confirmed]), 200)
    side["ability_unattested"].clear()
    verify_abilities(dict(side, ability_executed=[confirmed]), 200)
    for index, bad in (
        (0, 139),
        (1, 32),
        (2, 142),
        (3, 140),
        (3, 182),
        (4, []),
        (4, ["queued"]),
        (4, ["cooldown_started"] * 2),
    ):
        modified = confirmed.copy()
        modified[index] = bad
        with pytest.raises(ValueError, match="证据"):
            verify_abilities(dict(side, ability_executed=[modified]), 200)
    with pytest.raises(ValueError, match="技能请求"):
        verify_abilities(dict(side, ability_requests=[[140, 32]]), 200)


def test_unattested_skill_is_audited_but_does_not_count_as_executed():
    audit = BattleAudit()
    audit.observe(observation(130))
    with pytest.raises(ValueError, match="技能请求身份"):
        audit.request(130, {1: (NS(kind=ActionKind.ACTIVATE_ABILITY, ability_id="unknown"),)})
    audit.request(130, {1: (NS(kind=ActionKind.ACTIVATE_ABILITY, ability_id=ABILITY, source_entity=28),)})
    data = {"ability_id": ABILITY, "expected_execution_tick": 131, "attestation_deadline_tick": 171}
    queued = NS(owner=1, tick=130, entity_id=28, event_type="ability_command_queued", data=data)
    for tick in range(131, 171):
        audit.observe(observation(tick, events=(queued,)))
    expired = NS(
        owner=1,
        tick=171,
        entity_id=28,
        event_type="action_unattested",
        data=dict(
            data,
            kind="activate_ability",
            requested_tick=130,
            observed_execution_tick=171,
            reason="ability_runtime_missing_during_attestation",
        ),
    )
    audit.observe(observation(171, events=(queued, expired)))
    verify_abilities(audit.sides[1], 171)
    record = summarize([{"audit": audit.report(), "student_owner": 1, "terminal_tick": 171}])["student"]
    assert (record["ability_requests"], record["ability_unconfirmed"], record["ability_executed"]) == (1, 1, 0)


def test_teacher_windows_include_partial_last_period_and_stop_at_limit():
    from fl_royale.reward_audit import verify_windows

    rows = [
        {
            "terminal_tick": end,
            "windows": windows,
            "first_frame": 5,
            "decisions": 2,
            "student_owner": 0,
            "boundary_checks": 2,
            "boundary_changes": 1,
            "audit": {"sides": [empty_side(), empty_side()]},
        }
        for end, windows in ((136, 2), (140, 2), (6111, 1174))
    ]
    timing = {"student_windows": 1178, "student_scored_windows": 6, "teacher_views": 1202, "decision_windows": 1182}
    verify_windows(rows, timing)
    for key, value in timing.items():
        with pytest.raises(ValueError, match="窗口"):
            verify_windows(rows, {**timing, key: value - 1})
    for tick in (0, 10):
        with pytest.raises(ValueError, match="首帧"):
            verify_windows([dict(rows[0], first_frame=tick), *rows[1:]], timing)
    side = rows[0]["audit"]["sides"][0]
    for key, command in (("queued", [130, 131, DECK[0]]), ("ability_queued", [130, 9, 131, 171])):
        side[key].append(command)
        with pytest.raises(ValueError, match="执行拍"):
            verify_windows(rows, timing)
        side[key].clear()
    rows[0]["windows"] += 1
    rows[1]["windows"] -= 1
    with pytest.raises(ValueError, match="端上决策"):
        verify_windows(rows, timing)


@pytest.mark.parametrize("owner,cell", [(0, 575), (1, 0)])
def test_sampled_cell_matches_world_target_and_request_tick(owner, cell):
    from fl_royale.reward_audit import verify_placements

    side = {**empty_side(), "queued": [[160, 161, DECK[0]]], "targets": [0], "plays": [[161, 160, DECK[0]]]}
    row = {
        "audit": {"sides": [side, side]},
        "student_owner": owner,
        "decisions": 3,
        "trained_decisions": 3,
        "placement_decisions": 1,
        "sampled_cells": [[160, cell]],
    }
    verify_placements(row)
    for bad in ([[160, 575 - cell]], [[159, cell]], [[160, 576]], []):
        with pytest.raises(ValueError, match="落点|采样格"):
            verify_placements(dict(row, sampled_cells=bad))
