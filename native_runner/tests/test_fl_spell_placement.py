"""核验同拍法术覆盖、双方朝向及休眠王塔保护。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fl_royale.on_device.python import spell_placement as spell


def battlefield(owner=1, entities=(), king_hp=7728, side_hp=4858):
    def position(x, y):
        return (x, y) if owner == 1 else (18000 - x, 32000 - y)

    towers = tuple(
        SimpleNamespace(
            owner=1-owner, tower_kind=kind, position=position(x, y),
            hitpoints=hp, max_hitpoints=7728 if kind == "king" else 4858, status=(),
        )
        for kind, x, y, hp in (
            ("king", 9000, 3000, king_hp),
            ("princess_left", 3500, 6500, side_hp),
            ("princess_right", 14500, 6500, 4858),
        )
    )
    units = tuple(
        SimpleNamespace(
            owner=1-owner, position=position(x, y), hitpoints=hp, visible=True,
            entity_kind="troop", velocity=None, native_data_global_id=gid,
        )
        for x, y, hp, gid in entities
    )
    return SimpleNamespace(owner=owner, towers=towers, entities=units)


def cell(x, y):
    return y * 18 + x


@pytest.mark.parametrize("card", [spell.FIREBALL, spell.LOG])
def test_spell_uses_board_and_keeps_sleeping_king_safe(card):
    legal = np.ones(576, bool)
    empty = spell.scores(battlefield(), card, legal)
    assert empty[cell(8, 20)] == 0
    assert empty[cell(3, 6)] > 0
    assert empty[cell(8, 3)] == 0
    units = ((8500, 19500, 900, 1), (9200, 20000, 200, 1))
    if card == spell.FIREBALL:
        contested = spell.scores(battlefield(entities=units), card, legal)
        assert contested[cell(8, 20)] > empty[cell(3, 6)]
    np.testing.assert_array_equal(empty, spell.scores(battlefield(owner=0), card, legal))
    awake = spell.scores(battlefield(side_hp=0), card, legal)
    assert awake[cell(8, 3)] > 0


def test_log_needs_ground_evidence_and_tracks_direction(monkeypatch):
    monkeypatch.setattr(
        spell, "archetype",
        lambda gid: SimpleNamespace(is_airborne_known=bool(gid), is_airborne=gid == 2),
    )
    legal = np.ones(576, bool)
    air = battlefield(entities=((8500, 19500, 900, 2),))
    ground = battlefield(entities=((8500, 19500, 900, 1),))
    assert spell.scores(air, spell.LOG, legal)[cell(8, 25)] == 0
    assert spell.scores(ground, spell.LOG, legal)[cell(8, 25)] > 0
    assert spell.scores(ground, spell.LOG, legal)[cell(8, 16)] == 0
    legal[cell(8, 25)] = False
    assert spell.scores(ground, spell.LOG, legal)[cell(8, 25)] == 0
