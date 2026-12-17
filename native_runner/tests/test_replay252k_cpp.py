"""用原有事件策略和公式独立核对 C++ 博弈训练核心。"""

import os

import pytest
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from native_runner.training.replay252k import reinforcement as rl
from native_runner.training.replay252k.model import Policy, rotation_history


def test_variable_duration_advantages():
    lane = [rl.Decision((), (), 5., card=2, reward=r, value=v, duration=t)
            for r, v, t in [(0.03, 0.7, 1.), (-0.2, -0.4, 3.), (1., 0.2, 12.6)]]
    rl.finish(lane)
    advantage = value = full_return = 0.
    for row in reversed(lane):
        gamma = rl.RECIPE["gamma"] ** row.duration
        advantage = (row.reward + gamma * value - row.value
                     + gamma * rl.RECIPE["gae_lambda"] ** row.duration * advantage)
        full_return = row.reward + gamma * full_return
        mix = rl.RECIPE["mc_mix"]
        assert row.advantage == (1 - mix) * advantage + mix * (full_return - row.value)
        value = row.value
    with pytest.raises(RuntimeError, match="持续时间"):
        rl.ops().advantages([0.], [1.], [0.], .99, .95)


def _reference(model, heads, rows, device):
    width = max(len(r.history) for r in rows)
    data = torch.tensor([r.history + ((0,) * 7,) * (width - len(r.history)) for r in rows], device=device)[..., :6]
    idx = torch.arange(len(rows), device=device), torch.tensor([len(r.history)-1 for r in rows], device=device)
    hidden = model.encode(data)[idx]
    side = torch.full_like(data[..., 1], 2)
    age, cells, _ = rotation_history(data, side, with_cells=model.placement is not None)
    context = hidden + model.s(side[idx])
    raw = model.card_scores(context, age[idx])
    mask = torch.zeros_like(raw, dtype=torch.bool)
    for i, row in enumerate(rows):
        mask[i, list(row.cards)] = True
    logits = raw.masked_fill(~mask, -torch.inf)
    cards = torch.tensor([r.card for r in rows], device=device)
    if heads is not None:
        water = hidden.new_tensor([[r.elixir / 10] for r in rows])
        gate = heads.gate(torch.cat((hidden, water), -1))
        scores = F.log_softmax(logits, -1) + F.logsigmoid(gate)
        dist = Categorical(logits=torch.cat([F.logsigmoid(-gate), scores[:, 1:]], -1))
        values = heads.value(hidden).squeeze(-1)
        logp = dist.log_prob(cards)
    played = [i for i, r in enumerate(rows) if r.card]
    if not played:
        return logp, values
    chosen = cards[played]
    u = context[played] + model.c(chosen)
    grid = model.other(u)[:, 32:]
    if cells is not None:
        previous = cells[idx][played].gather(1, chosen[:, None]).squeeze(1)
        grid = grid + model.placement(u, previous)
    legal = torch.tensor([rows[i].legal for i in played], device=device)
    locations = torch.tensor([rows[i].cell for i in played], device=device)
    grid_logp = Categorical(logits=grid.masked_fill(~legal, -torch.inf)).log_prob(locations)
    if heads is None:
        return logits.log_softmax(-1).gather(1, cards[:, None]).squeeze(1), grid_logp
    return logp.index_add(0, torch.tensor(played, device=device), grid_logp), values


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cpu":
        yield "cpu"
        return
    if not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        pytest.skip("CUDA 逐元素对照需要可用显卡及 CUBLAS_WORKSPACE_CONFIG=:4096:8")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield "cuda"
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("mode", ["ppo", "wait", "duel"])
def test_cpp_loss_and_all_gradients(memory, mode, device):
    torch.manual_seed(199)
    model = Policy(placement_memory=memory, rotation_context=memory).to(device)
    heads = rl.Heads().to(device)
    with torch.no_grad():
        for p in (*model.parameters(), *heads.parameters()):
            if torch.count_nonzero(p) == 0:
                p.normal_(std=.02)
    history = ((0,) * 7, (2, 2, 576, 3, 8, 1, 60), (4, 1, 0, 4, 7, 2, 80), (2, 2, 0, 5, 7, 3, 100))
    chosen = {"wait": [0]*4, "ppo": [2, 0, 3, 2], "duel": [2, 2, 3, 2]}[mode]
    rows = [rl.Decision(history[:i+1], (2, 3, 5), 2.5+i, card=c, cell=i,
                        legal=(True,)*575 + (False,) if c else ()) for i, c in enumerate(chosen)]
    if mode == "duel":
        a, b = _reference(model, None, rows, device)
        rewards = a.new_tensor([1., -1., -1., 0.])
        expected = -(rewards.exp() * (a + b)).sum() / rewards.exp().sum()
        batch = rl.RolloutBatch(model, rows)
        ids, index = next(batch.minibatches(len(rows)))
        logits, _, u, previous = batch.policy(model, ids, index)
        loss = rl.ops().transfer_loss(logits, u, previous, batch.cards[index],
                                      batch.cells[index], batch.legal[index],
                                      rewards, rl.placement_weights(model))
    else:
        a, b = _reference(model, heads, rows, device)
        logp, value = rl.score(model, heads, rows)
        torch.testing.assert_close((logp, value), (a, b), atol=0, rtol=0)
        old = a.detach() + a.new_tensor([.6, .1, -.1, -.7])
        adv = a.new_tensor([-1., 1., -1., 1.])
        returns = a.new_tensor([.2, .5, -.2, 1.])
        ratio = (a - old).exp()
        expected = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean() + .5 * F.mse_loss(b, returns)
        loss, kl = rl.ops().ppo_loss(logp, value, old, adv, returns, .2)
        torch.testing.assert_close(kl, (ratio - 1 - (a-old)).mean().detach(), atol=0, rtol=0)
        assert not kl.requires_grad
    torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    params = (*model.parameters(), *heads.parameters())
    actual_grad = torch.autograd.grad(loss, params, allow_unused=True)
    expected_grad = torch.autograd.grad(expected, params, allow_unused=True)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize("memory", [False, True])
def test_replay_heads_weighted_loss_and_gradients(device, memory):
    """包含填充、技能、缺失坐标和双方轮转，CUDA 使用常规训练的混合精度。"""
    torch.manual_seed(113)
    model = Policy(placement_memory=memory, rotation_context=memory).to(device)
    batch = torch.randint(2, 13, (4, 18, 6), dtype=torch.int32, device=device)
    batch[..., 1] = batch[..., 1] % 2 + 1
    batch[..., 2] *= 41
    batch[:, 0] = 0
    batch[1, 13:] = 0
    batch[2, 3, 0] = 1
    batch[2, 3, 2] = 0
    target = batch[:, 1:].long()
    card, side, cell, _, gap, _ = target.unbind(-1)
    history = batch[:, :-1].clone()
    history[..., 2].masked_fill_(history[..., 1] == 1, 0)
    game = torch.rand(len(batch), device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        h = model.encode(history)
        pred, ages, enemy = model.predict_encoded(h, history, side, card)
        actual = rl.ops().replay_forward(history, side, card, dict(model.named_parameters()), device == "cuda")
        torch.testing.assert_close(actual, (h, list(pred), ages, enemy), rtol=0, atol=0)
        active = card > 0
        valid = F.pad(active[:, :-1], (1, 0), value=True)
        weight = game[:, None] * torch.where((side == 2) & (cell > 0), 1.35, 1.)
        terms = []
        for logits, label, mask in zip(pred, (side, card, gap, cell - 1), (valid, active, active, cell > 0)):
            nll = F.cross_entropy(logits.flatten(0, 1), label.masked_fill(~mask, -100).flatten(), reduction="none")
            terms.append((nll.reshape_as(label) * weight).sum())
        ref = (.5 * terms[0] + terms[1] + .25 * terms[2] + terms[3]) / (valid * weight).sum()
        loss = rl.ops().replay_loss(actual[1], target, game, 1.35)
    torch.testing.assert_close(loss, ref, atol=0, rtol=0)
    params = tuple(model.parameters())
    torch.testing.assert_close(torch.autograd.grad(loss, params, retain_graph=True),
                               torch.autograd.grad(ref, params), rtol=0, atol=0)


def test_rollout_reuses_only_history_and_preserves_shuffle(device):
    import numpy as np

    torch.manual_seed(81)
    model = Policy(placement_memory=True, rotation_context=True).to(device)
    heads = rl.Heads().to(device)
    history = ((0,) * 7, (2, 2, 576, 3, 8, 1, 60), (4, 1, 0, 4, 7, 2, 80))
    rows = [
        rl.Decision(history[:1 + i % 3], (2, 3 + i), 1.5 + i, card=2 if i % 2 else 0,
                    cell=i, legal=tuple(j != 20+i for j in range(576)) if i % 2 else ())
        for i in range(7)
    ]
    batch = rl.RolloutBatch(model, rows)
    assert batch.history.shape[0] == 3
    order = []
    for ids, index in batch.minibatches(3, np.random.default_rng(2)):
        order.extend(ids.tolist())
        assert index.tolist() == ids.tolist()
        expected = _reference(model, heads, [rows[i] for i in ids], device)
        actual = batch.score(model, heads, ids, index)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert order == np.random.default_rng(2).permutation(len(rows)).tolist()
