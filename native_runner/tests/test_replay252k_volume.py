"""分阶段训练、奇数尾局与分批证据复核。"""

from collections import Counter

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import round_games as games, volume
from native_runner.tests.test_replay252k_duel import DECKS, RUNTIME
from native_runner.training.replay252k import reinforcement as rl


def test_full_schedule():
    rng = np.random.default_rng(71)
    decks = [(i,) for i in range(1904)]
    for epoch in (1, 2):
        fixtures = list(games.fixtures(decks, 242197, rng, epoch))
        assert len(set(seed for _, seed, _ in fixtures)) == 121099
        assert sum(len(owners) for _, _, owners in fixtures) == 242197
        assert fixtures[-1][-1] == (epoch - 1,)
        assert set(Counter(deck for deck, _, _ in fixtures).values()) == {63, 64}
    assert all(len(o) == 2 for _, _, o in games.fixtures(decks, 12, rng, 1))


def test_valid_labels_and_missing_coordinates():
    rng = np.random.default_rng(2)
    valid = np.ones((6, len(volume.TASKS)), dtype=bool)
    valid[0, 0] = False
    ids = np.array([0, 1, 2, 3, 2, 3])
    chosen = volume.allocate(valid, 4, ids)
    assert chosen[4:].all() and not chosen[2:4].any()
    assert not (chosen & ~valid).any()
    extra, masks = volume.supplements(ids[:2], 4 - chosen.sum(0), np.ones(4), rng)
    assert sum(len(group) for group, _ in extra) == 1
    assert (chosen.sum(0) + np.concatenate(masks).sum(0) == 4).all()
    with pytest.raises(ValueError):
        volume.allocate(valid, 4, np.array([0, 1, 2, 3, 2, 2]))
    history = torch.tensor([[[0, 0, 0], [2, 2, 123], [3, 1, 0]]] * 2)
    target = torch.tensor([[[2, 2, 123], [3, 1, 7], [4, 2, 11]]] * 2)
    got = volume.enforce_mask(history, history.clone(), target, torch.tensor([True, False]), torch.Generator())
    assert got[:, 1, 2].tolist() == [0, 123] and history[0, 1, 2] == 123


def test_streamed_round(tmp_path):
    from native_runner.training.replay252k import duel

    n = 10
    common = dict(reason="native_final_result", ticks=4500, result=[1, -1], executed=2)
    with volume.Journal(tmp_path / "ppo-1.jsonl.gz") as log:
        for seed in range(n):
            log.append(dict(common, seed=seed + 1))
    batches = [dict(matches=m, steps=1, decisions=2*m, plays=2*m, scored=2*m, clipped=0,
                    loss=1., kl=.03, early_stop=True, max_play_drift=0., max_wait_drift=0.,
                    max_gradient_norm=1., advantage_std=1.) for m in (4, 4, 2)]
    ppo = dict(matches=n, journal=log.report(), recipe=rl.RECIPE, runtime=RUNTIME, batches=batches,
               updates=3, steps=3, decisions=20, offline_plays=n, early_stops=3, awr=1., value_mse=1., kl=.03, loss=1.)
    with volume.Journal(tmp_path / "duel-1.jsonl.gz") as log:
        for i in range(n):
            log.append(dict(common, deck=DECKS[(i//2)%2], seed=i//2+1, hog_owner=i%2, plays=[1, 1]))
    players = {role: dict(role=role, sha256=str(i)*64, joint=.2, loss=1., gate="trained")
               for i, role in enumerate(("general", "hog"))}
    cross = dict(matches=n, journal=log.report(), recipe=duel.RECIPE, runtime=RUNTIME,
                 players=players, hog_wins=5, general_wins=5, draws=0, transfer=dict(plays=20, steps=3, loss=1.))
    row = dict(epoch=1, train_recipe=dict(round_games=n, hog26_only=False, fresh_holdout=None),
               hog26=dict(games=n), train_history_mix=dict(games=2*n, general_games=n),
               train_mask=dict(games=n), task_games=dict.fromkeys(volume.TASKS, n),
               reinforcement=ppo, duels=cross)
    games.validate(tmp_path, row, DECKS, n)
    with pytest.raises(ValueError):
        games.validate(tmp_path, dict(row, train_mask=dict(games=n-1)), DECKS, n)
    cross["players"]["hog"]["gate"] = "legacy_fixed"
    with pytest.raises(ValueError, match="出牌门"):
        games.validate(tmp_path, row, DECKS, n)
    cross["players"]["hog"]["gate"] = "trained"
    cross["journal"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="摘要"):
        games.validate(tmp_path, row, DECKS, n)


def test_fixed_arena_quota_and_full_replay_audit(tmp_path):
    from native_runner.training.replay252k import duel

    assert volume.LEGACY_ARENA_GAMES == 500
    rng = np.random.default_rng(71)
    common = dict(reason="native_final_result", ticks=4500, result=[1, -1], executed=2)
    with volume.Journal(tmp_path / "ppo-1.jsonl.gz") as ppo:
        for seed in range(1, 501):
            ppo.append(dict(common, seed=seed))
    with volume.Journal(tmp_path / "duel-1.jsonl.gz") as cross:
        fixtures = list(games.fixtures(DECKS, volume.LEGACY_ARENA_GAMES, rng, 1))
        assert len(fixtures) == 250
        for deck, seed, owners in fixtures:
            assert owners == (0, 1)
            for owner in owners:
                cross.append(dict(common, deck=deck, seed=int(seed)+1, hog_owner=owner, plays=[1, 1]))
    players = {role: dict(role=role, sha256=str(i)*64, joint=.2, loss=1.)
               for i, role in enumerate(("general", "hog"))}
    for n, specialist in ((242197, False), (1200, True)):
        general = 0 if specialist else n
        row = dict(epoch=1, train_recipe=dict(round_games=n, arena_games=500, hog26_only=specialist,
                                              fresh_holdout=None),
                   hog26=dict(games=n), train_history_mix=dict(games=general+n, general_games=general),
                   train_mask=dict(games=n), task_games=dict.fromkeys(volume.TASKS, n),
                   reinforcement=dict(matches=500, journal=ppo.report(), recipe=rl.LEGACY_RECIPE, runtime=RUNTIME,
                                      updates=125, steps=125, decisions=1000, offline_plays=n,
                                      awr=1., value_mse=1., kl=0., loss=1.),
                   duels=dict(matches=500, journal=cross.report(), recipe=duel.LEGACY_RECIPE, runtime=RUNTIME,
                              players=players, hog_wins=250, general_wins=250, draws=0,
                              transfer=dict(plays=1000, steps=63, loss=1.)))
        games.validate(tmp_path, row, DECKS, n)
        for stage in ("reinforcement", "duels"):
            for count in (499, 501, n):
                with pytest.raises(ValueError, match="配额"):
                    games.validate(tmp_path, {**row, stage: dict(row[stage], matches=count)}, DECKS, n)
        with pytest.raises(ValueError, match="配额"):
            games.validate(tmp_path, dict(row, train_mask=dict(games=500)), DECKS, n)
        row["train_recipe"]["arena_games"] = n
        with pytest.raises(ValueError, match="500"):
            games.validate(tmp_path, row, DECKS, n)

@pytest.mark.parametrize("only", [True, False])
def test_specialist_target_tracks_samples(only):
    from native_runner.training.replay252k import hog26, train

    n, size = 242197, 4553
    samples = np.arange(size)
    rng = np.random.default_rng(71)
    plan = train.batches(samples, rng.integers(1, 288, n), rng)
    assert np.array_equal(np.sort(np.concatenate([group for group, _ in plan])), samples)
    general = 0 if only else n
    row = dict(train_recipe=dict(round_games=n, hog26_games=size, arena_games=500, hog26_only=only),
               hog26=dict(games=size, unique_games=size, recipe=hog26.ROUND_RECIPE),
               train_history_mix=dict(games=general+size, general_games=general),
               train_mask=dict(games=n), task_games=dict.fromkeys(volume.TASKS, n),
               reinforcement=dict(matches=500), duels=dict(matches=500))
    assert volume.validate(row, n) == 500
    for key in ("games", "unique_games"):
        with pytest.raises(ValueError, match="配额"):
            volume.validate(dict(row, hog26=dict(row["hog26"], **{key: n})), n)
    row["train_recipe"].pop("hog26_games")
    with pytest.raises(ValueError, match="配额"):
        volume.validate(row, n)
    row["hog26"].update(games=n, recipe=hog26.LEGACY_ROUND_RECIPE)
    row["train_history_mix"]["games"] = general+n
    assert volume.validate(row, n) == 500


@pytest.mark.parametrize("only", [False, True])
def test_single_pass_and_auxiliary_batches(only):
    from native_runner.training.replay252k import train

    class Labels:
        def targets(self, batch):
            labels = torch.zeros(batch.shape[0], batch.shape[1]-1, dtype=torch.long)
            return labels, labels[..., None].expand(-1, -1, 4), labels[..., None].expand(-1, -1, 3)

    rng = np.random.default_rng(71)
    n = np.full(11, 4)
    ids = np.arange(len(n))
    sides = np.array([1, 2] + [0]*9)
    events = np.tile([[2, 1, 100, 100], [2, 2, 123, 120], [3, 1, 180, 140], [3, 2, 200, 160]], (len(n), 1))
    tables = [train.pack(events, n, mobile, "cpu", max_events=16) for mobile in (False, True)]
    plan = [] if only else train.batches(ids, n, rng)
    post = train.batches(ids[:2], n, rng)
    modes = [False]*len(plan)
    extra, swaps, masks = volume.prepare(plan, post, modes, tables, sides, False, torch.Generator(),
                                        Labels(), torch.arange(4) == 2, rng, len(n), n)
    assert torch.cat(masks).sum(0).tolist() == [len(n)]*len(volume.TASKS)
    assert len(swaps) == len(masks) == len(plan + extra + post)
    assert sum(len(group) for group, _ in extra) == 9
    for (group, _), swap, mask in zip(plan + extra + post, swaps, masks, strict=True):
        assert len(group) == len(swap) == len(mask)
    for (group, _), swap in zip(post, swaps[-len(post):], strict=True):
        assert swap.tolist() == (sides[group] == 1).tolist()
    for group, _ in extra:
        assert ((sides[group] > 0) == only).all()
