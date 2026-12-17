import pytest
import torch

from native_runner.training.replay252k import spells


def test_spell_neighborhood_does_not_wrap():
    indices, valid = spells.neighborhood(torch.tensor([1, 18, 19, 576]))
    assert [set(row[m].tolist()) for row, m in zip(indices, valid)] == [
        {0, 1, 18}, {16, 17, 35}, {0, 18, 19, 36}, {557, 574, 575}]


def test_spell_gradients_only_for_own_plays():
    mask = torch.tensor([False, False, True, True, False])
    target = torch.tensor([[[2, 2, 18], [4, 2, 20], [2, 1, 2], [1, 2, 0], [0, 0, 0]]])
    scores = torch.zeros(1, 5, 5, requires_grad=True)
    grid = torch.zeros(1, 5, 576, requires_grad=True)
    loss, stats = spells.spell_loss(scores, grid, target, mask)
    loss.backward()
    assert spells.training_report(stats)["plays"] == 1
    assert scores.grad[0, 0, 2] < 0 < scores.grad[0, 1, 2]
    assert scores.grad[0, 2:].count_nonzero() == 0
    assert grid.grad[0, 0, 17] < grid.grad[0, 0, 16] < 0 < grid.grad[0, 0, 18]
    assert grid.grad[0, 1:].count_nonzero() == 0
    loss, stats = spells.spell_loss(scores, grid, target * 0, mask)
    assert loss.item() == 0
    with pytest.raises(ValueError):
        spells.training_report(stats)


def test_spell_metrics_separate_card_and_placement():
    mask = torch.tensor([False, False, True, True, False])
    card = torch.tensor([[2, 3, 3, 4]])
    counts = spells.spell_counts(card, card > 1, torch.tensor([[2, 2, 4, 3]]),
                                 torch.tensor([[1, 18, 576, 1]]), torch.tensor([[1, 18, 575, 0]]), mask)
    report = spells.report(counts.sum(0))
    assert report == dict(plays=3, other=1, recall=2/3, false_positive=1, card=1/3,
                          cell=1/3, near=2/3, joint_near=1/3, joint=0)


def test_shared_encoder_gets_spell_supervision():
    from native_runner.training.replay252k.model import Policy

    model = Policy()
    table = spells.spell_mask(["<技能>", *sorted(spells.SPELLS), *(["其他"] * 102)], "cpu")
    history = torch.tensor([[[0, 0, 0, 0, 0, 0], [22, 1, 0, 1, 1, 1]]])
    target = torch.tensor([[[22, 1, 9], [2, 2, 25]]])
    (_, scores, _, grid), _ = model.predict(history, target[..., 1], target[..., 0])
    loss, _ = spells.spell_loss(scores, grid, target, table)
    loss.backward()
    grad = model.emb[0].weight.grad
    assert torch.isfinite(grad).all() and grad[22].abs().sum() > 0


def test_spell_vocabulary_and_weighted_negative():
    with pytest.raises(ValueError):
        spells.spell_mask(["<技能>", "fireball"], "cpu")
    mask = torch.tensor([False, False, True, False])
    target = torch.tensor([[[3, 2, 1]]])
    loss, _ = spells.spell_loss(torch.zeros(1, 1, 4), torch.zeros(1, 1, 576), target, mask)
    assert spells.V3_RECIPE["negative"] == 1.15 and spells.RECIPE["version"] == 4
    torch.testing.assert_close(loss, 0.5 * 1.25 * torch.log(torch.tensor(2.)))


def test_spell_record_requires_complete_and_missing_metrics():
    record = {"train_spells": spells.training_report(torch.tensor([5., 2., 1., 1., 1., 1.])),
              "dev": {mode: {"plays": 5, "spells": spells.report(torch.tensor([2, 3, 1, 1, 1, 1, 2, 1, 0]))}
                      for mode in ("complete", "mobile", "mobile_missing")}}
    spells.validate_record(record)
    record["dev"]["mobile_missing"]["spells"]["joint"] = float("nan")
    with pytest.raises(ValueError):
        spells.validate_record(record)
