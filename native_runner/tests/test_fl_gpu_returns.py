"""用独立标量公式核对双精度回报、变长轨迹。"""
import math

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import batch_games, batch_returns, reinforcement as rl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_terminal_advantages():
    recipe = rl.RECIPE
    gamma, decay, mix = (recipe[k] for k in ("gamma", "gae_lambda", "mc_mix"))
    expected, rows, offsets = [], [], [0]
    for n, outcome in [(1, -1), (7, 1), (9, 0), (5870, 1)]:
        lane = []
        for i in range(n):
            delay = 1.4 if i == n - 1 else 0.
            lane.append([math.sin(i), -.1, delay, delay + .2, outcome])
        rows.extend(lane)
        offsets.append(len(rows))
        value = gae = total = 0.
        result = []
        for j, (v, _, delay, dt, sign) in enumerate(reversed(lane)):
            r = sign * gamma**delay if not j else 0.
            d = gamma**dt
            gae = (r + d * value - v) + d * decay**dt * gae
            total = r + d * total
            result.append((1 - mix) * gae + mix * (total - v))
            value = v
        expected.extend(reversed(result))
    stats = torch.tensor(rows, dtype=torch.float64, device="cuda")
    edges = torch.tensor(offsets, device="cuda")
    result = batch_returns.advantages(stats, edges, recipe)
    torch.testing.assert_close(result, stats.new_tensor(expected), atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(result.float(), stats.new_tensor(expected).float(), atol=0., rtol=0.)
    stats[1, 3] = 0
    with pytest.raises(ValueError, match="持续时间"):
        batch_returns.advantages(stats, edges, recipe)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA"))])
def test_group_and_weights(device):
    counts = torch.arange(1, 13, device=device)
    batch = object.__new__(batch_games.TrainingBatch)
    batch.device, batch.history = device, counts
    batch.offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    batch.placed_rows = torch.tensor([0, 2, 3, 5, 44, 70, 77], device=device)
    batch.placement_offsets = torch.searchsorted(batch.placed_rows, batch.offsets)
    seen = []
    for group, inverse, index, lengths, placed, legal in batch.groups(np.random.default_rng(37), 8, unit=4):
        assert group.reshape(-1, 4).diff().eq(1).all()
        assert lengths == counts[group].tolist()
        assert torch.equal(group[inverse], torch.arange(12, device=device).repeat_interleave(counts)[index])
        assert torch.equal(placed, torch.isin(index, batch.placed_rows).nonzero().flatten())
        assert torch.equal(index[placed], batch.placed_rows[legal])
        seen.extend(index.tolist())
    assert sorted(seen) == list(range(78))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_device_history_and_incremental_rotation():
    from native_runner.training.replay252k import batch_actor, model, train

    events = np.array([[2, 2, 12, 6], [1, 2, 0, 7], [2, 1, 7, 20], [2, 2, 0, 30],
                       [4, 2, 2, 9], [3, 2, 4, 10]], dtype=np.int16)
    sizes = np.zeros(4098, dtype=np.int64)
    sizes[4095], sizes[4097] = 4, 2
    packed = train.pack(events, sizes, True, "cuda")
    assert packed[4095, 1:4, 4].tolist() == np.searchsorted(model.cuts, [6, 14, 10]).tolist()
    assert packed[4097, 1:3, 5].tolist() == [1, 2]
    assert not packed[4096].any()
    actor = batch_actor.LanePolicy(2, model.Policy(placement_memory=True).cuda(), rl.Heads().cuda())
    history = packed[[4095, 4097], :, :6].long()
    ages, cells = model.prefix_rotation(history, 2, with_cells=True)
    for count, added in [(1, 1), (3, 2), (3, 1), (4, 1), (4, 1)]:
        tokens = history[:, count-added:count]
        if added == 1:
            tokens = torch.cat((tokens, torch.zeros_like(tokens)), 1)
        actor.rotation(tokens, torch.full_like(actor.seen, count), torch.full_like(actor.seen, added))
        assert torch.equal(actor.ages, ages[:, count-1])
        assert torch.equal(actor.cells, cells[:, count-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_cuda_learner_paths():
    from native_runner.training.replay252k import model, neural, tactics

    torch.manual_seed(218)
    policy = model.Policy(placement_memory=True).cuda()
    heads = rl.Heads().cuda()
    heads.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True).cuda()
    history = np.zeros((4, 2, 6), np.int32)
    history[:, 1] = [5, 2, 16, 8, 1, 1]
    info = np.zeros((12, 9 + tactics.BOARD), np.int32)
    info[:, 0] = np.repeat(np.arange(4), 3)
    info[:, 1] = [0, 0, 1] * 4
    info[:, 2:7] = [50000, 2, 3, 4, 5]
    info[:, 7] = [0, 5, 0] * 4
    info[:, 8] = [0, 15, 0] * 4
    info[:, 9:15] = [180, 20, 2, 3, 4, 5]
    info[:, 15:27] = 4000
    stats = np.zeros((12, 5))
    stats[:, 3] = .2
    stats[:, 4] = np.repeat([1, -1, 0, 0], 3)
    legal = np.ones((4, 576), np.uint8)
    arrays = history, info, np.arange(0, 13, 3), stats, legal
    with torch.no_grad():
        batch = batch_games.TrainingBatch(policy, arrays)
        logp, value = batch.score(heads, *next(batch.groups(None, 4)))
        stats[:, :2] = torch.stack((value, logp), 1).cpu().numpy()
    opt = torch.optim.AdamW([*policy.parameters(), *heads.parameters()], lr=1e-6)
    rng = np.random.default_rng(71)
    result = batch_games.ppo_update(policy, heads, opt, rng, arrays, 2)
    assert result["quality"]["plays"] == 4 and result["quality"]["scored"] == 12 * result["steps"]
    assert heads.tactics.action.weight.grad.abs().sum() > 0
