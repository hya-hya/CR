"""神经局势策略的恢复、合法性、行为概率和梯度。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

import pytest
import torch

from native_runner.training.replay252k import batch_actor, neural, reinforcement as rl, tactics
from native_runner.training.replay252k.model import Policy


def test_resume_recipe_and_reject_corruption():
    heads = rl.Heads()
    config = neural.initialize(heads, {}, "a" * 64, "b" * 64)
    recipe = dict(hog26_tactics=config, general_sha256="b" * 64, hog26_only=True, arena="fl16-offline")
    metrics = dict(train_recipe=recipe, epoch=1, reinforcement=dict(matches=500, prior_end=0.,
                   batches=[dict(matches=500, prior=0., tactics_delta=.01)]))
    state = dict(hog26_tactics=config, metrics=metrics, parent_sha256="a" * 64,
                 rl_recipe=rl.RECIPE, rl_heads=heads.state_dict())
    restored = rl.restore(state)
    torch.testing.assert_close(tactics.snapshot(heads), tactics.snapshot(restored))
    assert all(param.requires_grad for param in restored.tactics.parameters())
    neural.initialize(restored, state, "c" * 64, "d" * 64)
    torch.testing.assert_close(tactics.snapshot(heads), tactics.snapshot(restored))
    for change in (dict(prior=1.), dict(tactics_delta=0.)):
        bad = deepcopy(state)
        bad["metrics"]["reinforcement"]["batches"][0].update(change)
        with pytest.raises(ValueError, match="衰减"):
            rl.restore(bad)
    for change in (dict(warm_sha256="e" * 64), dict(start=.1), dict(direct_parent="f" * 64)):
        bad = deepcopy(state)
        bad["hog26_tactics"].update(change)
        with pytest.raises(ValueError, match="人工初值"):
            rl.restore(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_legal_sample_rescore_and_board_gradients(monkeypatch):
    torch.manual_seed(91)
    model, heads = Policy(placement_memory=True), rl.Heads()
    neural.initialize(heads, {}, "a" * 64, "b" * 64)
    model.cuda().eval()
    heads.cuda()
    with torch.no_grad():
        for layer in (heads.tactics.action, heads.tactics.place[-1]):
            layer.weight.normal_(std=.05)
    # 固定图中的门控抽样以同时覆盖出牌和等待。
    draws = torch.tensor([0., 0., 1. - 2**-24, 1. - 2**-24], device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(batch_actor, "gate_uniform", lambda scores: draws)
        actor = batch_actor.BatchActor(2, [(model, heads)])
    actor.start()
    x = np.zeros(tuple(actor.device.shape), np.int32)
    x[:, :4] = [1, 1, 41500, 1]
    x[:, 4:8] = [2, 5, 7, 8]
    x[:, batch_actor.HEADER:-tactics.BOARD] = 0x00010001
    x[:, -tactics.BOARD:][:, :6] = [400, 30, 2, 5, 7, 8]
    x[:, -tactics.BOARD:][:, 6:18] = 3000
    x[1, -tactics.BOARD + 10] = 102
    x[2, -1] = 920
    actor.device.copy_(torch.from_numpy(x))
    picked = torch.tensor(actor.sample(SimpleNamespace(inputs=actor.device)), device="cuda")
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
                                     torch.nn.functional.pad(board, (0, 16)), scores.new_full((4, 1), .415), cards,
                                     torch.arange(2, device="cuda"), cells, legal, weights)
    torch.testing.assert_close(logp, picked[:, 3], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(value, picked[:, 2])
    logp.sum().backward()
    for sl in (slice(6, 12), slice(18, 50), slice(50, 82)):
        assert board.grad[:, sl].abs().sum() > 0
    for param in (heads.gate.weight, heads.tactics.action.weight, heads.tactics.place[-1].weight,
                  model.card[2].weight, model.other[2].weight, model.emb[0].weight):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
