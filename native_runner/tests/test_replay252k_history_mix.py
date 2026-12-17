import numpy as np
import pytest

from native_runner.training.replay252k.train import batches, history_modes


def test_history_mix_keeps_legacy_rng_and_paired_schedule():
    lengths = np.tile(np.arange(1, 288), 12)
    ids = np.arange(len(lengths))
    control, candidate, legacy = (np.random.default_rng(71) for _ in range(3))
    for _ in range(3):
        a, b, old = (batches(ids, lengths, rng) for rng in (control, candidate, legacy))
        for (a_ids, a_length), (b_ids, b_length), (old_ids, old_length) in zip(a, b, old, strict=True):
            assert a_length == b_length == old_length
            np.testing.assert_array_equal(a_ids, b_ids)
            np.testing.assert_array_equal(a_ids, old_ids)
        base = history_modes(control, len(a), 0.6)
        new = history_modes(candidate, len(b), 0.85)
        np.testing.assert_array_equal(base, [legacy.random() < 0.6 for _ in old])
        assert np.all(~base | new)


@pytest.mark.parametrize("fraction", [-1, 1.01, float("nan")])
def test_history_mix_rejects_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        history_modes(np.random.default_rng(7), 10, fraction)


def test_history_mix_endpoints():
    assert not history_modes(np.random.default_rng(7), 5, 0).any()
    assert history_modes(np.random.default_rng(7), 5, 1).all()
