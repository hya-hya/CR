"""速猪专精样本绑定、留出隔离和监督审计。"""

import hashlib
import json

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import hog26
from native_runner.training.replay252k.train import MOBILE_SCENARIOS, mobile_joint, objective, pack, rotate_matches


def test_winners_follow_source_side_and_partition(tmp_path, monkeypatch):
    rows = [dict(replay_tag=tag, outcome=outcome, source_side=side, source_hog_ticks=[42])
            for tag, outcome, side in (("甲", "win", "team"), ("乙", "win", "opponent"),
                                       ("丙", "close_loss", "team"))]
    raw = "\n".join(map(json.dumps, rows)).encode()
    path = tmp_path / "part-000000.jsonl"
    path.write_bytes(raw)
    monkeypatch.setattr(hog26, "SCAN", tmp_path)
    monkeypatch.setattr(hog26, "SCAN_SHA", hashlib.sha256(raw).hexdigest())
    events = np.array([[2, 2, 1, 42], [2, 1, 4, 42], [2, 1, 7, 42]])
    args = (["乙", "丙", "甲"], ["<技能>", *hog26.DECK], events, np.ones(3, dtype=int))
    sides = hog26.winning_sides(*args)
    assert sides.tolist() == [2, 0, 1]
    assert hog26.select(np.array([1, 2]), sides).tolist() == [2]
    with pytest.raises(ValueError):
        hog26.select(np.array([1]), sides)
    batch = rotate_matches(pack(events, args[-1], True, "cpu"), torch.tensor(sides == 1))
    assert batch[[0, 2], 1, 1:3].tolist() == [[2, 1], [2, 570]]
    events[2, 3] += 1
    with pytest.raises(ValueError, match="原始记录"):
        hog26.winning_sides(*args)
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="摘要"):
        hog26.winning_sides(*args)


def test_specialist_actor_weight_reaches_policy():
    target = torch.tensor([[[2, 2, 7, 1, 1, 1], [2, 1, 7, 2, 1, 2]]])
    pred = [torch.zeros(1, 2, width, requires_grad=True) for width in (3, 124, 32, 576)]
    weight = hog26.RECIPE["actor_weight"]
    objective(pred, target, actor_weight=weight).backward()
    for logits in pred:
        torch.testing.assert_close(logits.grad[0, 0].norm(), weight * logits.grad[0, 1].norm())


def test_post_training_evidence_required():
    dev = {k: dict(plays=20, card_nll=1., cell_nll=2., joint=.1) for k in MOBILE_SCENARIOS}
    stats = dict(recipe=hog26.RECIPE, games=2, steps=1, plays=32, lr=1e-6,
                 loss=2., dev_games=1, dev=dev, mobile_joint=mobile_joint(dev))
    hog26.validate({"hog26": stats}, mobile_joint)
    for key, value in (("games", 0), ("steps", 0), ("plays", 0), ("loss", float("nan")),
                       ("recipe", {}), ("mobile_joint", 0.2), ("dev_games", 0)):
        with pytest.raises(ValueError):
            hog26.validate({"hog26": dict(stats, **{key: value})}, mobile_joint)


def test_variant_extraction_requires_winning_deck_and_tower():
    from native_runner.training.replay252k.hog26_variants import extract

    deck = [dict(card_key=k) for k in hog26.DECK]
    deck[1]["card_key"] = "ice-golem-hero"
    deck[4]["card_key"] = "musketeer-ev1"
    player = dict(deck=deck, tower_card=dict(card_key="tower-princess"))
    battle = dict(result="defeat", team=dict(players=[{}]), opponent=dict(players=[player]))
    payload = dict(battle=battle, events=[dict(side="opponent", kind="play_card",
                                              card_key="hog-rider", replay_tick_20hz=130)])
    assert extract("甲", payload)[1::3] == ["opponent", [130]]
    player["tower_card"]["card_key"] = "other"
    assert extract("甲", payload) is None
    player["tower_card"]["card_key"] = "tower-princess"
    deck[4]["card_key"] = "archers"
    assert extract("甲", payload) is None


def test_expanded_binding_preserves_exact_and_holdout(tmp_path, monkeypatch):
    raw = json.dumps([[tag, "team", list(hog26.DECK), "tower-princess", [42]]
                      for tag in ("甲", "乙", "丙")]).encode()
    path = tmp_path / "variants.json"
    path.write_bytes(raw)
    monkeypatch.setitem(hog26.VARIANT_RECIPE, "variants_sha256", hashlib.sha256(raw).hexdigest())
    args = (path, list("甲乙丙"), ["<技能>", *hog26.DECK], np.array([[2, 1, 5, 42]] * 3), np.ones(3, int))
    exact = np.array([1, 0, 0])
    expanded = hog26.expanded_sides(*args, exact)
    assert hog26.select(np.array([0, 1]), expanded).tolist() == [0, 1]
    assert exact.tolist() == [1, 0, 0]
    with pytest.raises(ValueError, match="冲突"):
        hog26.expanded_sides(*args, np.array([2, 0, 0]))
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="摘要"):
        hog26.expanded_sides(*args, exact)


def test_expanded_selection_uses_exact_specialist_dev():
    from native_runner.training.replay252k.train import selection_key

    def row(general, specialist):
        dev = {name: dict(plays=20, card_nll=1., cell_nll=2., joint=general) for name in MOBILE_SCENARIOS}
        return dict(train_recipe=dict(scenarios=MOBILE_SCENARIOS), dev=dev, mobile_joint=mobile_joint(dev),
                    score=4., hog26=dict(recipe=hog26.VARIANT_RECIPE, mobile_joint=specialist))

    assert selection_key(row(.07, .10)) < selection_key(row(.08, .09))
