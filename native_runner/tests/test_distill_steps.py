"""蒸馏训练应保留每条监督、空动作分支与原有的梯度。"""
import copy

import pytest
import torch
from torch.nn import functional as F

from native_runner.training.replay252k import distill_steps as steps
from native_runner.training.replay252k import neural, reinforcement, skills


def _data(labels, device="cpu"):
    n = len(labels)
    board = torch.zeros(n, 98, dtype=torch.int32)
    board[:, 2:6] = torch.arange(2, 6)
    board[:, 6:18] = 2000
    extra = torch.zeros(n, 112, dtype=torch.int32)
    extra[:, 15] = 1
    allowed = torch.zeros(n, 124, dtype=torch.bool)
    allowed[:, 2:6] = True
    cell = torch.where(labels > 1, torch.arange(n) % 576, -1)
    grid = torch.randn(n, 576)
    mask = torch.ones_like(grid, dtype=torch.bool)
    mask[labels <= 1] = False
    x = [board, torch.rand(n), torch.randn(n, 192), torch.randn(n, 124), allowed,
         labels, cell, mask, grid, extra]
    return [v.to(device) for v in x]


def _heads():
    model = reinforcement.Heads()
    model.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True)
    model.forms = skills.Forms()
    return model.eval()


def _reference(heads, x):
    joint, tiles = steps.forward(heads, x)
    y = x[5]
    ce = F.cross_entropy(joint, y, reduction="none")
    loss = ce.mean()
    if (y > 0).any():
        loss = loss + .08 * ce[y > 0].mean()
    if (y == 1).any():
        loss = loss + .10 * ce[y == 1].mean()
    if (y > 1).any():
        loss = loss + .25 * F.cross_entropy(tiles, x[6][y > 1])
    return loss


@pytest.mark.parametrize("cards", [[0, 0], [1, 0, 1], [0, 2, 0], [0, 1, 2, 3, 4, 0]])
def test_distill_losses_and_gradients(cards):
    torch.manual_seed(18)
    labels = torch.tensor(cards)
    x = _data(labels)
    plays = (labels > 1).nonzero().flatten()
    if len(plays):
        plays = F.pad(plays, (0, 32 - len(plays)), value=-1)
    expected = _heads()
    actual = copy.deepcopy(expected)
    old_loss = _reference(expected, x)
    loss = steps.objective(actual, x, plays)
    torch.testing.assert_close(loss, old_loss)
    old_loss.backward()
    loss.backward()
    for a, b in zip(expected.parameters(), actual.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


@pytest.mark.parametrize("n, rate", [(1, 0), (256, 0), (512, 1), (771, 31), (531328, 21)])
def test_distill_shuffle_and_tail(n, rate):
    labels = torch.zeros(n, dtype=torch.long)
    if rate:
        labels[::rate] = 3
    torch.manual_seed(4)
    order = torch.randperm(n)
    torch.manual_seed(4)
    batches = list(steps.minibatches(labels))
    assert len(batches) == (n + 255) // 256
    assert torch.equal(torch.cat([i for i, _ in batches]), order)
    for indices, slots in batches:
        true_plays = (labels[indices] > 1).nonzero().flatten()
        assert torch.equal(slots[slots >= 0], true_plays)
        assert not len(slots) or slots[0] >= 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 图")
def test_graph_capture_preserves_updates_and_skips_unused_placement():
    torch.manual_seed(28)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = _data(torch.tensor(([0] * 256) + [0, 1, 2, 4] * 64), "cuda")
        model = _heads().cuda()
        fast = steps.Updates(model, x)
        reference = steps.Updates(copy.deepcopy(model), x)
        for i in range(12):
            idx = torch.arange(256, device="cuda") + 256 * (i % 2)
            idx = idx.roll(i)
            slots = (x[5][idx] > 1).nonzero().flatten()
            reference._step(idx, slots)
            fast.step(idx, slots)
        torch.cuda.synchronize()
        assert fast.steps == 12 and len(fast.graphs) == 2
        for a, b in zip(model.parameters(), reference.heads.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        assert fast.optimizer.state[model.forms.place[0].weight]["step"].item() == 6
        assert fast.optimizer.state[model.gate.weight]["step"].item() == 12
