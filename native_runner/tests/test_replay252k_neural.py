"""纯神经速猪的因果前缀、门和落点、换边及冻结验收。"""
import numpy as np
import pytest
import torch

from native_runner.training.replay252k import batch_actor, duel, ladder, neural, tactics
from tools.hog26_scout_metrics import labels


def test_public_events_causal_and_incremental():
    events = torch.zeros(1, 18, 6, dtype=torch.long)
    events[0, 1:, 0] = torch.arange(2, 19)
    events[0, 1:, 1] = torch.tensor([1, 2, 1, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1])
    events[0, :, 3] = torch.arange(18)
    actor = object.__new__(batch_actor.LanePolicy)
    actor.public = torch.zeros(1, 17, dtype=torch.long)
    seen = 0
    for count in (1, 2, 3, 3, 5, 7, 8, 10, 10, 11, 12, 14, 16, 18):
        added = max(1, count - seen)
        tokens = torch.zeros(1, 2, 6, dtype=torch.long)
        tokens[:, :added] = events[:, count-added:count]
        board = actor.public_board(torch.zeros(1, tactics.BOARD), tokens, torch.tensor([count]), torch.tensor([added]))
        encoded = neural.public_events(events, torch.tensor([0]), torch.tensor([count-1]))
        torch.testing.assert_close(board[:, tactics.BOARD:].long(), encoded)
        cards = [int(c[0]) for c in events[0, :count] if c[1] == 1]
        assert encoded[0, :8].tolist() == (cards[::-1]+[0]*8)[:8]
        seen = count


def test_labels_after_execution_and_censoring():
    x = np.zeros((12, 91), dtype=int)
    x[:, 0] = np.repeat([0, 1], 6)
    x[:, 9] = [130, 135, 150, 155, 250, 260]*2
    x[[1, 6, 8], 7] = [11, 22, 33]
    target = labels(x)
    assert target[0, :4].tolist() == [-1]*4
    assert target[0, 4:].tolist() == [22]*3
    assert target[2, :4].tolist() == [22, -1, -1, -1]
    assert target[2, 4:].tolist() == [33]*3
    assert target[3].tolist() == [33, 22, -1, -1, 0, 0, -1]
    assert target[5, 4:].tolist() == [-1]*3


@pytest.mark.parametrize("sequence", [False, True])
def test_neural_scores_ignore_legacy_preferences(sequence):
    head = neural.NeuralTactics(towers=True, sequence=sequence)
    head.freeze_scout()
    for layer in [head.action, head.place[-1]]:
        torch.nn.init.normal_(layer.weight)
    board = torch.zeros(2, tactics.BOARD + 16*int(sequence), dtype=torch.long)
    board[:, :6] = torch.tensor([150, 5, 2, 4, 6, 8])
    logits = torch.full((2, 124), -torch.inf)
    logits[:, [2, 4, 6, 8]] = torch.tensor([1., 7., -20., -30.])
    water, h = torch.ones(2, 1), torch.randn(2, 192)
    actual = head(board, water, h, logits)
    other = head(board, water, h, torch.where(logits.isfinite(), -logits, logits))
    for a, b in zip(actual, other, strict=True):
        torch.testing.assert_close(a, b)
    assert torch.equal(actual[0].isneginf(), logits.isneginf())
    legal = torch.rand(2, 576) > .5
    card = torch.tensor([4, 6])
    grid = head.grid(actual[3], None, None, card, legal, None)
    assert torch.equal(grid.isfinite(), legal)
    assert all(p.requires_grad != sequence for p in head.predict.parameters())
    assert head.action.weight.requires_grad and head.towers.life[0].weight.requires_grad


def test_mirror_uses_same_deck_and_disjoint_owners():
    plans = [ladder.schedule([], 29121, cross, 1, mirror=True) for cross in (False, True)]
    for plan in plans:
        assert len(plan) == 1024 and len(set(plan)) == 1024
        for (deck, seed, owner), second in zip(plan[::2], plan[1::2], strict=True):
            assert deck == duel.HOG and owner == 0 and second == (deck, seed, 1)
    assert set(plans[0]).isdisjoint(plans[1])
    assert ladder.MIRROR["min_wins"] == 1639


def test_neural_prior_must_be_absent():
    cfg = dict(recipe=neural.RECIPE, units=[], start=0., clean=neural.CLEAN, baseline=neural.BASELINE,
               warm_sha256="f"*64, examples=10)
    row = dict(train_recipe=dict(hog26_tactics=cfg, hog26_only=True, general_sha256=neural.BASELINE))
    tactics.verify(dict(hog26_tactics=cfg), row)
    with pytest.raises(ValueError, match="人工初值"):
        tactics.verify(dict(hog26_tactics=cfg, hog26_prior={}), row)
