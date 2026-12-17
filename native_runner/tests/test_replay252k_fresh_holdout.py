import numpy as np

from native_runner.training.replay252k.fresh_holdout import replay_group, scratch_partition


def test_hidden_opponent_coords_match_same_group():
    x = np.array([[2,1,3,10],[3,2,8,20]])
    y = x.copy()
    y[0,2] = 200
    assert replay_group(x) == replay_group(y)
    y[1,2] = 200
    assert replay_group(x) != replay_group(y)


def test_fresh_holdout_only_from_original_train_and_groups_duplicates():
    n = np.ones(3004,dtype=np.int64)
    z = np.array([[2,2,(i//2)%576+1,i//2] for i in range(len(n))])
    canonical = (np.arange(3000), np.arange(3000,3002), np.arange(3002,3004))
    train, dev, hold = scratch_partition(z,n,canonical,73)
    assert set(hold).issubset(canonical[0])
    assert set(train).isdisjoint(hold)
    assert set(train//2).isdisjoint(hold//2)
    np.testing.assert_array_equal(dev, canonical[1])
    np.testing.assert_array_equal(hold, scratch_partition(z,n,canonical,73)[2])
