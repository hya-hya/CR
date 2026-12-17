"""速猪实时策略的衰减、合法性、行为概率和梯度。"""

from copy import deepcopy

import pytest
import torch

from native_runner.tests.test_replay252k_strategy import historical_fixture
from native_runner.training.replay252k import batch_actor, hog26, reinforcement as rl, tactics
from native_runner.training.replay252k.model import Policy


def calibrated():
    model = Policy(placement_memory=True)
    heads = rl.Heads()
    cards = ["<技能>", *hog26.DECK]
    state = historical_fixture(model, heads, cards, None, specialist=True)
    state["metrics"] = dict(train_recipe=dict(state, hog26_only=True))
    return model, heads, cards, state


def test_remove_only_original_offsets():
    model, heads, cards, parent = calibrated()
    config = tactics.configure(model, heads, parent)
    bias = model.card[2].bias.detach().clone()
    with torch.no_grad():
        heads.gate.bias.add_(.2)
        model.card[2].bias.add_(.1)
        model.other[2].weight.add_(.01)
    for epoch in range(1, 6):
        for done in range(0, 500, 32):
            start = tactics.remaining(config, epoch, done / 500)
            end = tactics.remaining(config, epoch, min(500, done + 32) / 500)
            tactics.decay(model, heads, cards, config, start - end)
        assert end == max(0., 1 - .25 * epoch)
    torch.testing.assert_close(heads.gate.bias, torch.tensor([.2]), atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(heads.gate.weight, torch.zeros_like(heads.gate.weight), atol=5e-5, rtol=1e-5)
    for i, (name, unit) in enumerate(zip(hog26.DECK, config["units"], strict=True), 2):
        offset, x, y, _ = hog26.PRIOR["cards"][name]
        assert model.card[2].bias[i].item() == pytest.approx(bias[i].item() + .1 - offset, abs=1e-5)
        assert model.other[2].weight[32 + 18 * y + x, unit].item() == pytest.approx(.01, abs=1e-5)


def test_resume_recipe_and_reject_corruption():
    model, heads, cards, state = calibrated()
    config = tactics.configure(model, heads, state)
    state.update(hog26_tactics=config, hog26_prior_applied=False, rl_recipe=rl.RECIPE, rl_heads=heads.state_dict())
    recipe = state["metrics"]["train_recipe"]
    recipe.update(hog26_tactics=config, hog26_prior_applied=False, arena="fl16-offline")
    state["metrics"].update(epoch=1, reinforcement=dict(matches=500, prior_end=.75,
                            batches=[dict(matches=500, prior=.75, tactics_delta=.01)]))
    restored = rl.restore(state)
    torch.testing.assert_close(tactics.snapshot(heads), tactics.snapshot(restored))
    assert tactics.configure(model, restored, state)["start"] == .75
    with pytest.raises(ValueError, match="原生并行"):
        rl.Actor(model, restored)
    for change in (dict(prior=1.), dict(tactics_delta=0.)):
        bad = deepcopy(state)
        bad["metrics"]["reinforcement"]["batches"][0].update(change)
        with pytest.raises(ValueError, match="衰减"):
            rl.restore(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.parametrize("explore", [False, True])
def test_legal_sample_rescore_and_board_gradients(explore):
    torch.manual_seed(91)
    model, heads, _, state = calibrated()
    tactics.configure(model, heads, state)
    model.cuda().eval()
    heads.cuda()
    with torch.no_grad():
        for layer in (heads.tactics.action, heads.tactics.place[-1]):
            layer.weight.normal_(std=.05)
    actor = batch_actor.BatchActor(2, [(model, heads)])
    actor.start()
    shift = None
    if explore:
        shift = torch.tensor([3., -3., -3., 3.], device="cuda")
        actor.policies[0].gate_shift.copy_(shift)
    x = actor.inputs
    x[:, :4] = [1, 1, 41500, 1]
    x[2:, 3] = 16777216
    x[:, 4:8] = [2, 5, 7, 8]
    x[:, 268:-tactics.BOARD] = 0x00010001
    x[:, -tactics.BOARD:][:, :6] = [400, 30, 2, 5, 7, 8]
    x[:, -tactics.BOARD:][:, 6:18] = 3000
    x[1, -tactics.BOARD + 10] = 102
    x[2, -1] = 920
    picked = torch.tensor(actor.sample(), device="cuda")
    cards = picked[:, 0].long()
    assert cards[:2].min() >= 2 and cards[2:].max() == 0
    weights = dict(model.named_parameters())
    history = torch.zeros(4, 1, 6, device="cuda", dtype=torch.long)
    scores, *parts = rl.ops().policy(history, torch.ones(4, device="cuda", dtype=torch.long), weights)
    blocked = torch.ones_like(scores, dtype=torch.bool)
    blocked[:, [2, 5, 7, 8]] = False
    legal = (torch.arange(576, device="cuda") % 2 == 0).expand(2, -1)
    cells = picked[:2, 1].long()
    assert not (cells % 2).any()
    board = torch.tensor(x[:, -tactics.BOARD:], device="cuda", dtype=torch.float, requires_grad=True)
    logp, value = heads.tactics.score(heads, (scores.masked_fill(blocked, -torch.inf), *parts),
                                     board, scores.new_full((4, 1), .415), cards,
                                     torch.arange(2, device="cuda"), cells, legal, weights, shift=shift)
    torch.testing.assert_close(logp, picked[:, 3], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(value, picked[:, 2])
    logp.sum().backward()
    for sl in (slice(6, 12), slice(18, 50), slice(50, 82)):
        assert board.grad[:, sl].abs().sum() > 0
    for param in (heads.gate.weight, heads.tactics.action.weight, heads.tactics.place[-1].weight,
                  model.card[2].weight, model.other[2].weight, model.emb[0].weight):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
