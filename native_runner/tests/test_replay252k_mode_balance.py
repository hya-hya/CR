import numpy as np
import torch
from native_runner.training.replay252k.mode_balance import summarize_modes
from native_runner.training.replay252k.train import objective


def test_weighting_is_equivalent_to_repeating_a_game():
    rng = torch.Generator().manual_seed(9)
    target = torch.tensor([[[2,2,1,0,1,0],[0,0,0,0,0,0]],
                           [[3,1,2,0,0,0],[2,2,1,0,1,0]]])
    p = tuple(torch.randn(2, 2, 4, generator=rng) for _ in range(4))
    ids = [0, 1, 1]
    torch.testing.assert_close(objective(p, target, torch.tensor([1., 2.])),
                               objective(tuple(x[ids] for x in p), target[ids]))


def test_modes_pool_counts_and_report_small_groups():
    base = np.array([[1, 1, 1, 1], [3, 0, 1, 0], [2, 1, 1, 1]])
    new = base.copy()
    new[1, 3] = 1
    report = summarize_modes(np.array(["Ranked", "A", "B"]), base, new, None)
    assert report["non_ranked_combined"]["candidate"]["joint"] == .4
    assert report["Ranked"]["delta_ci95"] is None
