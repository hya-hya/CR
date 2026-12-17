"""25 万场事件训练的时序、数据隔离与移动端一致性。"""

import numpy as np
import torch

from fl_royale.on_device.python.replay_policy import CUTS, ReplayPolicy
from native_runner.training.replay252k.model import Policy, cuts, cycle_indices
from native_runner.training.replay252k.train import batches, inputs, objective, pack, split


def test_split_and_batch_coverage():
    n = np.arange(15000) % 276
    train, dev, test = split(n)
    np.testing.assert_array_equal(test, np.random.default_rng(71).permutation(len(n))[:5000])
    assert len(dev) == 5000
    assert not set(train) & set(dev)
    assert not set(test) & (set(train) | set(dev))
    assert n[train].min() > 0
    plan = batches(train, n, np.random.default_rng(3))
    assert all(np.all(n[indices] < length) and length <= 288 for indices, length in plan)
    np.testing.assert_array_equal(np.sort(np.concatenate([a for a, _ in plan])), np.sort(train))


def test_visibility_and_timing():
    z = np.array([[7, 1, 556, 100], [1, 2, 0, 103], [9, 2, 33, 109], [11, 2, 7, 120]])
    n = np.array([3, 0, 1])
    table = pack(z, n, True, "cpu")
    x = inputs(table, True)
    assert x[0, 1].tolist() == [7, 1, 0, 5, np.searchsorted(CUTS, 100), 1]
    assert x[0, 2].tolist() == [9, 2, 33, 5, np.searchsorted(CUTS, 9), 2]
    assert table[0, 1, 2] == 556
    assert not x[0, 3:].any() and not x[1].any()
    assert x[2, 1, 4] == np.searchsorted(CUTS, 120)
    full = pack(z, n, False, "cpu")
    assert inputs(full, False)[0, 1:4, 2].tolist() == [556, 0, 33]


def test_loss_masks_and_end():
    target = torch.tensor([[[5, 2, 23, 1, 1, 1], [1, 2, 0, 1, 0, 2], [0] * 6, [0] * 6]])
    pred = [torch.zeros(1, 4, size, requires_grad=True) for size in (3, 124, 32, 576)]
    loss = objective(pred, target)
    assert torch.isfinite(loss)
    loss.backward()
    for logits, count in zip(pred, (3, 2, 2, 1)):
        assert (logits.grad.abs().sum(-1) > 0).tolist() == [[i < count for i in range(4)]]


@torch.inference_mode()
def test_incremental_mobile_parity():
    assert CUTS == cuts
    model = Policy().eval()
    policy = ReplayPolicy(dict(ids=np.arange(122), **{k: v.numpy() for k, v in model.state_dict().items()}))
    z = np.array([[2, 1, 111, 100], [1, 2, 0, 110], [123, 2, 576, 112], [45, 1, 3, 112], [3, 2, 19, 6000]])
    x = inputs(pack(z, np.array([len(z)]), True, "cpu"), True)
    hidden = model.encode(x)[0]
    history = [policy.h]
    for card, side, cell, tick in z:
        if card != 1:
            policy.append(card, side, cell if side == 2 else 0, tick)
            history.append(policy.h)
    np.testing.assert_allclose(hidden[: len(history)].numpy(), history, atol=1e-5, rtol=1e-5)


def test_paired_intervals():
    from native_runner.training.replay252k.train import paired_intervals

    pilot = np.array([[10, 3, 2, 1], [20, 6, 4, 2]])
    best = np.array([[10, 4, 2, 2], [20, 8, 4, 4]])
    result = paired_intervals(best, pilot, repeats=100)
    np.testing.assert_allclose(result["card"], [0.1, 0.1])
    assert result["cell"] == [0, 0]
    np.testing.assert_allclose(result["joint"], [0.1, 0.1])
    with np.testing.assert_raises(ValueError):
        paired_intervals(best[::-1], pilot)


def test_metrics_only_count_controlled_side_plays():
    from native_runner.training.replay252k.train import evaluate

    z = np.array([[4, 1, 7, 10], [1, 2, 0, 12], [3, 2, 4, 13], [4, 2, 4, 14], [3, 2, 5, 15]])
    n = np.array([3, 2])
    tables = [pack(z, n, mobile, "cpu") for mobile in (False, True)]
    model = Policy()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.card[-1].bias[3] = 1
        model.other[-1].bias[32 + 3] = 1
    counts = np.zeros((2, 4), dtype=int)
    report = evaluate(model, tables, np.array([1, 0]), n, per_game=counts)
    for mode in ("complete", "mobile"):
        assert report[mode]["plays"] == 3
        assert report[mode]["card"] == report[mode]["cell"] == 2 / 3
        assert report[mode]["joint"] == 1 / 3
    np.testing.assert_array_equal(counts, [[1, 1, 1, 1], [2, 1, 1, 0]])


def test_cycle_owner_skill_reset_and_cap():

    rows = [[0, 0], [7, 2], [7, 1], [1, 2], [8, 2], [7, 2]] + [[8, 2]] * 20
    history = torch.tensor([rows])
    side = torch.full((1, len(rows)), 2)
    ages = cycle_indices(history, side)
    assert ages[0, :6, 7].tolist() == [0, 1, 1, 1, 2, 1]
    assert ages[0, -1, 7] == 16
    assert ages[0, -1, 8] == 1
    assert not ages[..., :2].any()
    assert not ages[..., 9:].any()
    assert cycle_indices(history, side - 1)[0, :, 7].tolist() == [0, 0] + [1] * (len(rows) - 2)
    torch.testing.assert_close(cycle_indices(history[:, :5], side[:, :5]), ages[:, :5])


@torch.inference_mode()
def test_cycle_scores_match_device_without_target_leakage():
    model = Policy().eval()
    model.cycle.weight.normal_(0, 0.05)
    model.deck[-1].weight.normal_(0, 0.1)
    model.deck[-1].bias.normal_(0, 0.1)
    model.cycle.bias.copy_(torch.linspace(-2, 2, 17))
    rows = [[3, 2, 50, 10], [5, 1, 300, 50], [1, 2, 0, 70], [4, 2, 111, 75], [3, 2, 56, 130]]
    x = inputs(pack(np.array(rows), np.array([len(rows)]), False, "cpu"), False)
    policy = ReplayPolicy(dict(ids=np.arange(122), **{k: v.numpy() for k, v in model.state_dict().items()}))
    h = model.encode(x)
    for side in (1, 2):
        owner = torch.full_like(x[..., 0], side)
        labels = torch.zeros_like(owner)
        scores = model.heads(h, owner, labels, cycle_indices(x, owner))[1]
        torch.testing.assert_close(scores, model.heads(h, owner, labels + 123, cycle_indices(x, owner))[1])
        if side == 1:
            left = scores
        else:
            right = scores
    for i in range(len(rows) + 1):
        np.testing.assert_allclose(policy.card_scores(1), left[0, i].numpy(), atol=1e-5)
        np.testing.assert_allclose(policy.card_scores(2), right[0, i].numpy(), atol=1e-5)
        if i < len(rows):
            policy.append(*rows[i])


def test_training_step_updates_cycle_head():
    z = np.array([[5, 2, 6, 10], [7, 1, 9, 20], [6, 2, 10, 30], [5, 2, 8, 40]])
    batch = pack(z, np.array([4]), True, "cpu")
    history = inputs(batch, True)
    labels = batch[:, 1:].long()
    side = labels[..., 1]
    ages = cycle_indices(history, side)
    model = Policy()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    h = model.encode(history)
    output = model.heads(h, side, labels[..., 0], ages)
    torch.testing.assert_close(output[1], model.card(h + model.s(side)))
    loss = objective(output, labels)
    loss.backward()
    assert torch.isfinite(model.cycle.weight.grad).all()
    assert model.cycle.weight.grad[2].abs().sum() > 0
    opt.step()
    assert model.cycle.weight.abs().sum() > 0


def test_discovery_loss_ignores_repeat_skill_and_padding():
    from native_runner.training.replay252k.train import discovery_loss

    target = torch.tensor([[[3, 2], [3, 2], [1, 2], [0, 0]]])
    ages = torch.zeros(1, 4, 124, dtype=torch.long)
    ages[0, 1, 3] = 1
    scores = torch.zeros(1, 4, 124, requires_grad=True)
    loss = discovery_loss(scores, target, ages)
    loss.backward()
    assert scores.grad[0, 0, 3] < 0
    assert not scores.grad[0, 1:].any()
    assert discovery_loss(scores[:, 1:], target[:, 1:], ages[:, 1:]).item() == 0


def test_discovery_ranking_has_no_gradient_on_seen_cards():
    from native_runner.training.replay252k.train import discovery_loss

    target = torch.tensor([[[4, 1]]])
    ages = torch.zeros(1, 1, 124, dtype=torch.long)
    ages[..., 3] = 6
    scores = torch.zeros(1, 1, 124, requires_grad=True)
    loss = discovery_loss(scores, target, ages)
    torch.testing.assert_close(loss, torch.tensor(np.log(121), dtype=torch.float32))
    loss.backward()
    assert not scores.grad[..., [0, 1, 3]].any()
    assert scores.grad[0, 0, 4] < 0 < scores.grad[0, 0, 5]


def test_deck_features_ignore_order_repeats_and_other_player():
    # 两种历史显示了相同的己方卡组，最后一次出牌的次序不同。
    history = torch.tensor([[[3, 1], [4, 1], [3, 1], [5, 2]], [[3, 1], [4, 1], [1, 1], [6, 2]]])
    side = torch.ones(2, 4, dtype=torch.long)
    ages = cycle_indices(history, side)
    assert not torch.equal(ages[0, -1], ages[1, -1])
    revealed = ages[:, -1] > 0
    assert revealed[0].nonzero().flatten().tolist() == [3, 4]
    assert torch.equal(revealed[0], revealed[1])
    model = Policy()
    h = torch.zeros(2, 4, model.s.embedding_dim)
    scores = model.heads(h, side, side, ages)[1]
    scores[:, -1, 7].sum().backward()
    assert model.deck[-1].weight.grad[7].abs().sum() > 0


def test_checkpoint_and_split_checks(tmp_path):
    import json

    import pytest

    from native_runner.training.replay252k.train import DATA_SHA, digest, load_checkpoint, verify_partitions

    tags = np.array(["a", "b", "c", "d"])
    parts = ([0, 1], [2], [3])
    for name, indices in zip(("train", "dev", "test"), parts):
        np.savetxt(tmp_path / (name + ".txt"), tags[indices], fmt="%s")
    verify_partitions(tmp_path, tags, parts)
    with pytest.raises(ValueError, match="编号或顺序"):
        verify_partitions(tmp_path, tags, ([1, 0], [2], [3]))

    path = tmp_path / "best.pt"
    torch.save({"data_sha256": DATA_SHA, "cards": ["a", "b"]}, path)
    sha = digest(path)
    (tmp_path / "test.json").write_text(json.dumps({"best": {"sha256": sha}}))
    assert load_checkpoint(tmp_path, ["a", "b"])[1] == sha
    with pytest.raises(ValueError, match="词表"):
        load_checkpoint(tmp_path, ["b", "a"])
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="测试报告"):
        load_checkpoint(tmp_path, ["a", "b"])


def test_history_audit_catches_duplicates_after_visibility_filter():
    import pytest

    from native_runner.training.replay252k.train import verify_histories

    z = np.array([[4, 1, 36, 120], [1, 2, 0, 85], [4, 1, 88, 120], [4, 2, 36, 120]])
    original = z.copy()
    n = np.array([1, 2, 1])
    with pytest.raises(ValueError, match="重复"):
        verify_histories(z, n, ([0], [2], [1]))
    verify_histories(z, n, ([0, 1], [], [2]))
    np.testing.assert_array_equal(z, original)
    with pytest.raises(ValueError, match="上限"):
        verify_histories(np.zeros((288, 4)), np.array([288]), ([0], [], []))


def test_previous_cell_is_causal_and_latest_unknown_clears_memory():
    rows = [[0, 0, 0], [3, 1, 576], [3, 2, 4], [1, 1, 0], [5, 1, 27], [3, 1, 0], [3, 1, 7]]
    history = torch.tensor([rows])
    for player, expected in [(1, [0, 576, 576, 576, 576, 0, 7]), (2, [0, 0, 4, 4, 4, 4, 4])]:
        side = torch.full((1, len(rows)), player)
        ages, cells = cycle_indices(history, side, with_cells=True)
        assert cells[0, :, 3].tolist() == expected
        torch.testing.assert_close(ages, cycle_indices(history, side))
        _, prefix = cycle_indices(history[:, :5], side[:, :5], with_cells=True)
        torch.testing.assert_close(prefix, cells[:, :5])


@torch.inference_mode()
def test_previous_cell_matches_incremental_mobile_scores():
    model = Policy(placement_memory=True).eval()
    model.placement.grid.weight.normal_(0, 0.05)
    model.placement.repeat.weight.normal_(0, 0.05)
    z = np.array([[3, 1, 12, 90], [3, 2, 576, 112], [5, 2, 35, 125], [3, 2, 1, 135], [3, 2, 0, 155]])
    for mobile in (True, False):
        policy = ReplayPolicy(dict(ids=np.arange(122), **{k: v.numpy() for k, v in model.state_dict().items()}))
        x = inputs(pack(z, np.array([len(z)]), mobile, "cpu"), mobile)
        for owner in (1, 2):
            side = torch.full_like(x[..., 0], owner)
            cards = torch.full_like(side, 3)
            (_, scores, _, grid), _ = model.predict(x, side, cards)
            other, _ = model.predict(x, side, cards + 2)
            torch.testing.assert_close(scores, other[1])
            if owner == 1:
                left = grid[0].numpy()
            else:
                right = grid[0].numpy()
        for j, row in enumerate(x[0]):
            if j:
                policy.append(*row[:3].tolist(), z[j - 1, 3])
            for player, expected in ((1, left), (2, right)):
                np.testing.assert_allclose(policy.placement_scores(player, 3), expected[j], atol=1e-5, rtol=1e-5)


def test_placement_zero_start_and_gradients():
    model = Policy(placement_memory=True)
    x = torch.tensor([[[0] * 6, [3, 2, 576, 4, 2, 1]]])
    side = torch.tensor([[2, 2]])
    cards = torch.tensor([[3, 3]])
    outputs, _ = model.predict(x, side, cards)
    base = model.other(model.encode(x) + model.s(side) + model.c(cards))[..., 32:]
    torch.testing.assert_close(outputs[-1], base)
    outputs[-1][..., -1].sum().backward()
    assert model.placement.grid.weight.grad.abs().sum() > 0
    assert model.placement.repeat.bias.grad.item() == 1


def test_subset_tables_preserve_unsorted_ids_and_width():
    from native_runner.training.replay252k.train import subset_tables

    z = np.array([[2, 1, 4, 100], [3, 2, 7, 102], [1, 1, 0, 105], [5, 2, 576, 111]])
    n = np.array([1, 2, 1, 0])
    ids = np.array([2, 3, 0])
    tables, local, lengths = subset_tables(z, n, ids, "cpu")
    np.testing.assert_array_equal(lengths[local], n[ids])
    for mobile, table in enumerate(tables):
        torch.testing.assert_close(table[local], pack(z, n, mobile, "cpu")[ids])


def test_selection_requires_full_history_and_best_epoch(tmp_path):
    import json

    import pytest

    from native_runner.training.replay252k.train import digest, verify_selection

    rows = [
        dict(epoch=i, score=loss + 1, dev={"mobile": {"card_nll": 1, "cell_nll": loss}})
        for i, loss in enumerate((3.4, 3.5), 1)
    ]
    log = tmp_path / "metrics.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)))
    path = tmp_path / "best.pt"
    for row in rows:
        torch.save({"epochs": 2, "metrics": row}, path)
        (tmp_path / "selection.json").write_text(json.dumps(dict(score=4.4, epochs=2, sha256=digest(path))))
        if row["epoch"] == 1:
            verify_selection(tmp_path)
        else:
            with pytest.raises(ValueError, match="最优轮次"):
                verify_selection(tmp_path)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="权重与验证记录"):
        verify_selection(tmp_path)
    log.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="轮次不完整"):
        verify_selection(tmp_path)


def test_rotation_zero_start_and_enemy_independent_of_next_action():
    from native_runner.training.replay252k.model import RotationContext

    model = Policy(placement_memory=True)
    rows = [[2, 1, 4, 105], [3, 2, 10, 112], [4, 1, 5, 136], [2, 2, 20, 161]]
    history = inputs(pack(np.array(rows), np.array([4]), True, "cpu"), True)
    side = torch.full_like(history[..., 0], 2)
    h = model.encode(history)
    old, _, enemy = model.predict_encoded(h, history, side, side)
    model.rotation = RotationContext()
    new, _, _ = model.predict_encoded(h, history, side, side)
    _, _, other = model.predict_encoded(h, history, side - 1, side + 3)
    torch.testing.assert_close(new, old)
    torch.testing.assert_close(enemy, other)
    torch.testing.assert_close(enemy, cycle_indices(history, side - 1))
    new[1][0, -1, 3].backward()
    assert model.rotation.output.weight.grad.abs().sum() > 0


@torch.inference_mode()
def test_rotation_mobile_parity_with_skill_and_more_than_eight_cards():
    model = Policy(rotation_context=True).eval()
    model.rotation.output.weight.normal_(0, 0.04)
    model.rotation.output.bias.normal_(0, 0.04)
    rows = [[i, 2, i, i * 30] for i in range(2, 12)] + [[1, 2, 0, 365], [3, 2, 45, 400], [3, 1, 75, 450]]
    x = inputs(pack(np.array(rows), np.array([len(rows)]), False, "cpu"), False)
    policy = ReplayPolicy(dict(ids=np.arange(122), **{k: v.numpy() for k, v in model.state_dict().items()}))
    expected = {}
    for side in (1, 2):
        owner = torch.full_like(x[..., 0], side)
        expected[side] = model.predict(x, owner, owner)[0][1][0].numpy()
    for j in range(len(rows) + 1):
        for side in (1, 2):
            np.testing.assert_allclose(expected[side][j], policy.card_scores(side), atol=1e-5, rtol=1e-5)
        if j < len(rows):
            policy.append(*rows[j])


def test_rotate_matches_preserves_timing_and_hides_new_opponent():
    from native_runner.training.replay252k.train import rotate_matches

    events = np.array([[3, 1, 1, 100], [1, 2, 0, 105], [4, 2, 576, 150], [5, 1, 16, 140]])
    batch = pack(events, np.array([3, 1]), False, "cpu")
    original = batch.clone()
    swap = torch.tensor([True, False])
    transformed = rotate_matches(batch, swap)
    torch.testing.assert_close(batch, original)
    torch.testing.assert_close(transformed[1], original[1])
    torch.testing.assert_close(transformed[..., 3:], original[..., 3:])
    torch.testing.assert_close(rotate_matches(transformed, swap), original)
    assert transformed[0, :, 1:3].tolist() == [[0, 0], [2, 576], [1, 0], [1, 1], [0, 0]]
    assert inputs(transformed, True)[0, :, 2].tolist() == [0, 576, 0, 0]
    assert transformed[0, 3, 2] == 1


def test_rotated_training_history_cannot_duplicate_holdout():
    import pytest

    from native_runner.training.replay252k.train import verify_histories

    z = np.array([[5, 1, 7, 120], [7, 2, 201, 145], [5, 2, 570, 120], [7, 1, 13, 145]])
    parts = ([0], [1], [])
    verify_histories(z, np.array([2, 2]), parts)
    with pytest.raises(ValueError, match="重复"):
        verify_histories(z, np.array([2, 2]), parts, rotate_sides=True)


def test_average_rejects_incompatible_or_nonfinite_weights():
    import pytest

    from native_runner.training.replay252k.average import midpoint

    parent = {"p": torch.tensor([1., 2.])}
    child = {"p": torch.tensor([5., 8.])}
    torch.testing.assert_close(midpoint(parent, child)["p"], torch.tensor([3., 5.]))
    torch.testing.assert_close(child["p"], torch.tensor([5., 8.]))
    for other in ({}, {"p": torch.ones(3)}, {"p": torch.tensor([1., float("nan")])}):
        with pytest.raises(ValueError):
            midpoint(parent, other)
