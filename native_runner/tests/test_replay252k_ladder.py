"""天梯专精的卡组隔离、换边取样与严格胜率门槛。"""


import numpy as np
import pytest

from native_runner.training.replay252k import duel, ladder, tactics, volume


@pytest.mark.parametrize("wins,passed", [(0, False), (400, False), (401, True), (500, True)])
def test_gate_counts_draws_and_requires_more_than_eighty(wins, passed):
    assert ladder.verdict(dict(hog_wins=wins, general_wins=0, draws=500 - wins))["passed"] is passed
    for bad in (-1, 0.5, True, 501):
        with pytest.raises(ValueError):
            ladder.verdict(dict(hog_wins=bad, draws=0, general_wins=500 - bad))
    with pytest.raises(ValueError):
        ladder.verdict(dict(hog_wins=401, general_wins=98, draws=0))


def test_paired_trajectories_exclude_both_frozen_sides():
    side = np.arange(8)
    count = np.arange(1, 9)
    info = np.repeat(side, count)[:, None]
    values = np.arange(len(info))[:, None]
    arrays = side[:, None], info, values, values + 100, values + 200
    hist, ids, memory, stats, legal = ladder.hog_rows(arrays)
    np.testing.assert_array_equal(hist[:, 0], [0, 3, 4, 7])
    np.testing.assert_array_equal(ids[:, 0], np.repeat(np.arange(4), [1, 4, 5, 8]))
    np.testing.assert_array_equal(memory[:, 0], np.r_[0, 6:15, 28:36])
    np.testing.assert_array_equal(stats, memory + 100)
    np.testing.assert_array_equal(legal, memory + 200)
    with pytest.raises(ValueError, match="换边"):
        ladder.hog_rows((hist[:-1], ids, memory, stats, legal))
    with pytest.raises(ValueError, match="不完整"):
        ladder.hog_rows((arrays[0], *(a[1:] for a in arrays[1:])))


def test_schedule_is_random_but_reproducible(monkeypatch):
    decks = [tuple(range(i, i + 8)) for i in range(95)]
    monkeypatch.setattr(ladder, "pool", lambda cards, split: decks if split == "train" else [])
    plan = ladder.schedule([], 71, False, 1)
    assert len(plan) == volume.ARENA_GAMES
    assert len({s for d, s, o in plan}) == 250
    assert plan == ladder.schedule([], 71, False, 1)
    for branch, epoch in ((False, 2), (True, 1)):
        other = ladder.schedule([], 71, branch, epoch)
        assert not {s for d, s, o in plan}.intersection(s for d, s, o in other)
    for (deck, seed, owner), second in zip(plan[::2], plan[1::2], strict=True):
        assert owner == 0 and second == (deck, seed, 1)
    for i in range(0, len(plan), 190):
        assert len(set(d for d, _, _ in plan[i:i + 190])) == min(95, (500 - i) // 2)


def test_real_ladder_split():
    cache = duel.ROOT / "artifacts/replay252k/data.npz"
    if not cache.exists() or not ladder.SOURCE.exists():
        pytest.skip("缺少本地天梯榜或词表")
    with np.load(cache) as z:
        cards = z["cards"].tolist()
    training, test = (set(map(frozenset, ladder.pool(cards, split))) for split in ("train", "test"))
    assert len(training) == 95 and len(test) == 32
    assert training.isdisjoint(test)
    assert frozenset(duel.HOG) not in training | test
    assert set().union(*training, *test) <= set().union(*duel.pool(cards))


def test_ladder_decay_is_continuous_and_never_negative():
    config = dict(recipe=tactics.LADDER_RECIPE, start=.75)
    assert tactics.remaining(config, 1, 1) == tactics.remaining(config, 2, 0) == .725
    assert tactics.remaining(config, 35, .5) == 0
    assert tactics.remaining(dict(config, recipe=tactics.RECIPE), 1, 1) == .5


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("size,start", [(32, 0), (20, 480)])
def test_pace_is_paired_and_only_uses_hog_outcomes(size, start, cross):
    recipe = tactics.PACE_RECIPE
    hog, other, shifts = ladder.perturbations(recipe, size, 131, 1, cross, start)
    assert np.all(hog[::2] == -hog[1::2]) and np.all(np.abs(hog) == 3)
    assert np.all(other[::2] == -other[1::2])
    if cross:
        assert not np.any(other) and np.array_equal(hog, shifts)
    else:
        assert np.array_equal(shifts.reshape(-1, 4)[:, [0, 3]].flatten(), hog)
        assert np.array_equal(shifts.reshape(-1, 4)[:, [1, 2]].flatten(), other)
    games = []
    for i, sign in enumerate(hog):
        owner = i % 2
        value = 1 if sign > 0 else -1
        games.append(dict(hog_owner=owner, result=[value, -value][::1 - 2 * owner]))
    assert ladder.pace_step(games, hog, recipe) == pytest.approx(recipe["gain"])
    assert ladder.pace_step(games, -hog, recipe) == pytest.approx(-recipe["gain"])
    for game in games:
        game["result"] = [0, 0]
    assert ladder.pace_step(games, hog, recipe) == 0
    with pytest.raises(ValueError):
        ladder.perturbations(recipe, size - 1, 131, 1, cross, start)
