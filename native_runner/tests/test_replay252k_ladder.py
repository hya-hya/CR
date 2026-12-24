"""天梯专精的卡组隔离、换边取样与严格胜率门槛。"""


import numpy as np
import pytest

from native_runner.training.replay252k import duel, ladder, tactics, volume


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("wins,passed", [(0, False), (1638, False), (1639, True), (2048, True)])
def test_gate_counts_draws(wins, passed, mirror):
    stats = dict(hog_wins=wins, general_wins=0, draws=2048 - wins)
    assert ladder.verdict(stats, mirror=mirror)["passed"] is passed
    for bad in (-1, 0.5, True, 2049):
        with pytest.raises(ValueError):
            ladder.verdict(dict(hog_wins=bad, draws=0, general_wins=2048 - bad))


def test_evaluation_version_and_batches():
    report = dict(matches=2048, width=1024, evaluation=dict(version=2, games=2048, batches=[1024, 1024]))
    assert volume.evaluation_target(report) == 2048
    assert volume.evaluation_target(dict(matches=500)) == 500
    for bad in (dict(matches=2048), dict(report, matches=500), dict(report, width=32),
                dict(report, evaluation=dict(report["evaluation"], batches=[2048]))):
        with pytest.raises(ValueError):
            volume.evaluation_target(bad)
    old = dict(hog_wins=400, draws=0, general_wins=100)
    with pytest.raises(ValueError):
        ladder.verdict(old)
    assert ladder.verdict(old, target=500, mirror=True)["passed"]
    assert not ladder.verdict(old, target=500)["passed"]


def test_paired_trajectories_exclude_both_frozen_sides():
    from native_runner.training.replay252k import batch_games

    assert not hasattr(ladder, "hog_rows")
    assert not hasattr(duel, "run") and not hasattr(duel, "transfer")
    plan = ladder.schedule([], 71, True, 1, mirror=True)
    matches = batch_games.cross_matches([(deck, seed-1, (owner,)) for deck, seed, owner in plan])
    # 对应原生学习表的前置条件。每组学习侧固定为首局 0 方、次局 1 方。
    assert [owner for _, owner in matches] == [0, 1] * (volume.ARENA_GAMES // 2)
    assert all(a.seed == b.seed and a.deck0 == b.deck1 for (a, _), (b, _) in
               zip(matches[::2], matches[1::2], strict=True))


def test_schedule_is_random_but_reproducible(monkeypatch):
    decks = [tuple(range(i, i + 8)) for i in range(95)]
    monkeypatch.setattr(ladder, "pool", lambda cards, split: decks if split == "train" else [])
    plan = ladder.schedule([], 71, False, 1)
    assert len(plan) == volume.ARENA_GAMES
    assert len({s for d, s, o in plan}) == 512
    assert plan == ladder.schedule([], 71, False, 1)
    for branch, epoch in ((False, 2), (True, 1)):
        other = ladder.schedule([], 71, branch, epoch)
        assert not {s for d, s, o in plan}.intersection(s for d, s, o in other)
    for (deck, seed, owner), second in zip(plan[::2], plan[1::2], strict=True):
        assert owner == 0 and second == (deck, seed, 1)
    for i in range(0, len(plan), 190):
        assert len(set(d for d, _, _ in plan[i:i + 190])) == min(95, (1024 - i) // 2)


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
