import numpy as np
import torch

from native_runner.training.replay252k.tail_balance import first_play_counts, tail_weights
from native_runner.training.replay252k.train import discovery_loss


def test_tail_count_is_training_only_per_game_and_side():
    z = np.array([[2, 1], [2, 1], [2, 2], [1, 2], [3, 2], [3, 1]])
    got = first_play_counts(z, np.array([4, 2]), [0], 4)
    np.testing.assert_array_equal(got, [0, 0, 2, 0])


def test_inverse_frequency_weights_preserve_average():
    counts = np.array([0, 0, 10, 50, 1000])
    w = tail_weights(counts, .5)
    assert w[2] > w[3] > w[4]
    np.testing.assert_allclose(np.average(w, weights=counts), 1)


def test_discovery_weights_do_not_change_the_default():
    logits = torch.randn(2, 3, 4)
    target = torch.tensor([[[2], [3], [0]], [[3], [2], [1]]])
    ages = torch.zeros(2, 3, 4, dtype=torch.long)
    torch.testing.assert_close(discovery_loss(logits, target, ages),
                               discovery_loss(logits, target, ages, torch.ones(4)))
