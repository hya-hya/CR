"""纯神经局势监督的可见性、左右映射与证据检查。"""
import pytest
import torch

from native_runner.training.replay252k import adaptation
from tools.prepare_hog26_adaptation import board


def test_reflection_preserves_identity_and_missing_cells():
    history = torch.zeros(1, 8, 6, dtype=torch.long)
    history[0, :, 2] = torch.tensor([0, 1, 18, 19, 36, 559, 576, 323])
    original = history.clone()
    state = torch.arange(82).reshape(1, -1)
    flipped, field = adaptation.reflect(history, state)
    assert flipped[0, :, 2].tolist() == [0, 18, 1, 36, 19, 576, 559, 308]
    assert field[0, :6].tolist() == state[0, :6].tolist()
    assert field[0, 6:18].tolist() == [6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16]
    for start in (18, 34, 50, 66):
        assert torch.equal(field[0, start:start+8], state[0, start+8:start+16])
    assert torch.equal(history, original)
    restored = adaptation.reflect(flipped, field)
    assert torch.equal(restored[0], history)
    assert torch.equal(restored[1], state)


def test_native_view_rotates_both_sides_and_rejects_missing_tower():
    objects = []
    for side in (0, 1):
        for x, y in ((9000, 3000), (3500, 6500), (14500, 6500)):
            objects.append(dict(cardId=-1, nativeObjectId=len(objects)+1, owner=side, x=x,
                                y=32000-y if side else y, hp=100+len(objects), maxHp=200))
    objects.append(dict(cardId=26000021, owner=1, x=2500, y=19000, hp=123, maxHp=200))
    raw = dict(tick=0, crownsRaw=[0, 0], objects=objects)
    bound = {}
    hp, forces = board(raw, 0, bound)
    assert hp == [100, 102, 101, 103, 105, 104]
    assert forces[26:28] == [1, 123]
    hp, forces = board(raw, 1, {})
    assert hp == [103, 104, 105, 100, 101, 102]
    assert forces[4:6] == [1, 123]
    with pytest.raises(ValueError):
        board(dict(raw, tick=135, objects=objects[1:]), 0, bound)


def test_training_report_is_bound_to_quota():
    report = dict(recipe=adaptation.RECIPE, steps=391, reflected=100000, card_nll=.5, cell_nll=2., gate_mse=.03)
    adaptation.verify(report)
    for change in (dict(steps=390), dict(reflected=0), dict(gate_mse=float("nan")),
                   dict(recipe=dict(adaptation.RECIPE, samples=199999))):
        with pytest.raises(ValueError):
            adaptation.verify({**report, **change})
