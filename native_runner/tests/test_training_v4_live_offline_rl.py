from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from native_runner.training.v4.live_replays import LiveFrame, LiveReplay, observed_gate, terminal_return
from native_runner.training.v4.train_live_offline_rl import (
    Features, action_interval_targets, advantage_weights, fixed_replay_split, interval_action_nll, run_training,
    split_replays,
)


def test_gate_requires_rotation_cycle_and_elixir_to_agree():
    before = LiveFrame(100, 0, 60_000, (1, 2, 3, 4), (5, 6, 7, 8), [], False)
    after = replace(before, tick=106, elixir=31_000, hand=(1, 5, 3, 4), cycle=(6, 7, 8, 2))
    costs = {2: 3}
    assert observed_gate(before, after, costs) == 1
    assert observed_gate(before, replace(after, elixir=51_000), costs) is None
    assert observed_gate(before, replace(after, cycle=(6, 8, 7, 2)), costs) is None
    assert observed_gate(before, replace(before, tick=106, elixir=61_000), costs) == 0
    assert observed_gate(before, replace(before, tick=106), costs) is None
    assert observed_gate(before, replace(after, tick=120), costs) is None


def test_absolute_clock_uses_elapsed_time_and_zero_terminal_potential():
    assert terminal_return(10, 35, 1.0, 0.25, gamma=0.9, shaping=0.2) == pytest.approx(0.9**5 - 0.05)
    assert terminal_return(20, 30, -1.0, -0.25, gamma=0.9, shaping=0.2) == pytest.approx(-0.9**2 + 0.05)
    weights = advantage_weights(torch.tensor([-5.0, 0.0, 5.0]), torch.zeros(3), 0.5)
    torch.testing.assert_close(weights, torch.tensor([0.25, 1.0, 3.0]))


def test_extended_rotation_keeps_interval_and_does_not_overwrite_wait(tmp_path):
    before = LiveFrame(100, 0, 60_000, (1, 2, 3, 4), (5, 6, 7, 8), [], False)
    middle = replace(before, tick=106, elixir=61_000)
    after = replace(before, tick=113, elixir=32_000, hand=(1, 5, 3, 4), cycle=(6, 7, 8, 2))
    replay = LiveReplay("fixture", tmp_path, "memfeed", tuple(range(1, 9)),
                        [before, middle, after], 1.0, 200, 0.0, 0)
    ids, steps = action_interval_targets(replay, [100, 106, 113], [0, -1, -1], [True] * 3, {2: 3})
    assert ids.tolist() == [-1, 0, -1]
    torch.testing.assert_close(steps, torch.tensor([0.0, 7 / 5, 0.0]))
    exact, _ = action_interval_targets(replay, [100, 106, 113], [0, 1, -1], [True] * 3, {2: 3})
    assert exact.tolist() == [-1, -1, -1]


def test_interval_likelihood_uses_wait_survival_and_preserves_gradient():
    probabilities = torch.tensor([0.8, 0.5, 0.6], dtype=torch.float64)
    log_wait = probabilities.log().requires_grad_()
    result = interval_action_nll(log_wait, torch.tensor([0, -1, 0]), torch.tensor([1., 0., 2.]), 1)
    expected = -torch.log1p(-probabilities[0] * probabilities[2].square())
    torch.testing.assert_close(result[0], expected)
    result.backward()
    assert log_wait.grad[0] > 0 and log_wait.grad[2] > 0
    assert log_wait.grad[1] == 0


def _match(index, score, *, has_act=True):
    n = 20
    strength = torch.full((n,), float(score))
    ones = torch.full((n,), 1.0)
    inputs = torch.stack([strength, ones], dim=1)
    labels = torch.zeros(n, dtype=torch.long)
    if has_act:
        labels[::4] = 1
    policy = torch.stack([labels.float() * 2 - 1, ones], dim=1)
    return Features(str(index), score, "fixture", f"{index:064x}", "memfeed",
                    torch.arange(n), policy, inputs, strength * 0.8, labels)


def test_match_split_is_disjoint_and_distributes_attested_actions():
    items = [_match(i, -1 if i < 8 else 1, has_act=i % 8 < 3) for i in range(16)]
    splits = split_replays(items, 71)
    assert [[r.tag for r in part] for part in splits] == [
        [r.tag for r in part] for part in split_replays(list(reversed(items)), 71)
    ]
    assert len({r.tag for part in splits for r in part}) == len(items)
    for part in splits:
        for score in (-1, 1):
            assert any(r.result == score and bool((r.gates == 1).any()) for r in part)
    with pytest.raises(ValueError, match="重复"):
        split_replays(items + [items[0]], 71)


def test_fixed_split_checks_source_and_exact_match_membership():
    items = [_match(i, -1 if i < 8 else 1) for i in range(16)]
    partitions = split_replays(items, 71)
    spec = {
        name: {"sources": [{"tag": item.tag, "sha256": item.source_sha256} for item in part]}
        for name, part in zip(("train", "validation", "test"), partitions, strict=True)
    }
    actual = fixed_replay_split(list(reversed(items)), spec)
    assert [[item.tag for item in part] for part in actual] == [[item.tag for item in part] for part in partitions]
    duplicated = [*items[:-1], replace(items[-1], source_sha256=items[0].source_sha256)]
    with pytest.raises(ValueError, match="重复对局"):
        fixed_replay_split(duplicated, spec)
    spec["test"]["sources"][0]["sha256"] = "changed"
    with pytest.raises(ValueError, match="来源已变化"):
        fixed_replay_split(items, spec)


@pytest.mark.parametrize("gate_update", ["projected", "adam"])
@pytest.mark.parametrize("gate_exported", [False, True])
def test_reward_fit_changes_only_selected_heads(gate_update, gate_exported):
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2)
    model.value_head = torch.nn.Linear(2, 1)
    model.gate_head = torch.nn.Sequential(torch.nn.Linear(2, 2))
    for parameter in model.parameters():
        parameter.data.zero_()
    original_encoder = model.encoder.weight.detach().clone()
    args = SimpleNamespace(critic_epochs=80, critic_lr=0.025, adv_temperature=0.5, gate_epochs=30, gate_lr=0.03,
                           kl=2.0, max_kl=0.1, act_shares=(0.2, 0.4), interval_weight=0.35,
                           min_validation_act_matches=4 if gate_exported else 5, gate_update=gate_update)
    sets = [[_match(i, -1 if i % 2 == 0 else 1) for i in range(start, start + 4)] for start in (0, 4, 8)]
    report = run_training(model, sets, torch.device("cpu"), args)
    assert report["gate_epoch"] > 0
    assert report["gate_exported"] is gate_exported
    assert report["validation_act_matches"] == 4
    assert report["splits"]["test"]["value_trained"]["mae"] < report["splits"]["test"]["value_parent"]["mae"]
    assert report["splits"]["test"]["gate_trained"]["policy_kl"] <= args.max_kl
    applied = "gate_trained" if gate_exported else "gate_parent"
    assert report["splits"]["test"]["gate_checkpoint"] == report["splits"]["test"][applied]
    for key in ("act_nll", "wait_nll"):
        assert report["splits"]["validation"]["gate_trained"][key] <= report["splits"]["validation"]["gate_parent"][key]
    torch.testing.assert_close(model.encoder.weight, original_encoder, rtol=0, atol=0)


def test_conservative_advantage_has_neutral_dead_zone():
    from native_runner.training.v4.train_live_offline_rl import conservative_weights

    returns = torch.tensor([0.5, -0.5, 0.5, -0.5])
    values = torch.tensor([[-1., -1., 0., 0.], [1., 1., 0., 0.]])
    base = advantage_weights(returns, values.mean(0), 0.5)
    torch.testing.assert_close(conservative_weights(returns, values, 0.5, 0), base)
    weights = conservative_weights(returns, values, 0.5, 1)
    torch.testing.assert_close(weights[:2], torch.ones(2))
    torch.testing.assert_close(weights[2:], base[2:])


def test_repeated_folds_never_fit_held_match():
    from native_runner.training.v4.train_live_offline_rl import critic_folds

    items = [_match(i, -1 if i % 2 else 1) for i in range(18)]
    seen = set()
    for repeat in range(4):
        left, right = critic_folds(items, 71, repeat)
        assert len(left) + len(right) == len(items)
        assert not {i.source_sha256 for i in left} & {i.source_sha256 for i in right}
        assert {i.result for i in left} == {i.result for i in right} == {-1, 1}
        seen.add(tuple(i.tag for i in left))
    assert len(seen) > 1
    with pytest.raises(ValueError, match="重复"):
        critic_folds([*items, replace(items[0], tag="duplicate")], 71, 1)


def test_sparse_evidence_uses_unknown_rows_only_for_intervals():
    from native_runner.training.v4.train_live_offline_rl import gate_losses, join

    item = _match(1, 1)
    item.gates[1:4] = -1
    item.interval_ids = torch.full_like(item.gates, -1)
    item.interval_ids[1:3] = 0
    item.interval_steps = (item.interval_ids >= 0).float()
    data = join([item], torch.device("cpu"))
    logits = item.policy.clone().requires_grad_()
    logp = logits.log_softmax(-1)
    losses = gate_losses(logp, data, logp.detach(), torch.ones(20), 0.35)
    torch.testing.assert_close(losses["act_nll"], -logp[item.gates == 1, 1].mean())
    torch.testing.assert_close(losses["wait_nll"], -logp[item.gates == 0, 0].mean())
    torch.testing.assert_close(losses["interval_nll"], -torch.log1p(-logp[1:3, 0].sum().exp()))
    losses["balanced_advantage_nll"].backward()
    assert logits.grad[1:3].abs().min() > 0
    assert logits.grad[3].abs().sum() == 0


def test_robust_offline_selection_is_independent_of_test_returns():
    model = torch.nn.Module()
    model.value_head = torch.nn.Linear(2, 1)
    model.gate_head = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.SiLU(), torch.nn.Linear(4, 2))
    args = SimpleNamespace(critic_epochs=5, critic_lr=0.01, adv_temperature=0.5, gate_epochs=4, gate_lr=0.01,
                           kl=2.0, max_kl=0.1, act_shares=(0.2,), interval_weight=0.35,
                           min_validation_act_matches=3, gate_update="projected", crossfit_repeats=3,
                           uncertainty_penalty=1.0, critic_balances=(0., 0.5, 1.))
    from copy import deepcopy

    sets = [[_match(i, -1 if i % 3 else 1) for i in range(start, start + 9)] for start in (0, 9, 18)]
    a = deepcopy(model)
    first = run_training(a, sets, torch.device("cpu"), args)
    for item in sets[2]:
        item.returns.mul_(-1)
    second = run_training(model, sets, torch.device("cpu"), args)
    assert first["critic_validation"] == second["critic_validation"]
    assert first["gate_validation"] == second["gate_validation"]
    assert len(first["critic_validation"]) == 3
    torch.testing.assert_close(a.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_rehearsal_rejects_overlap_and_unseen_shards(tmp_path, monkeypatch):
    from native_runner.training.v4 import rl_rehearsal as review
    from native_runner.training.v4.train_imitation_cache import ReplayUnitV1, ShardTrainingPlanV1

    train = tmp_path / "train.txt"
    validation = tmp_path / "validation.txt"
    train.write_text("a\nb\n")
    validation.write_text("a\n")
    extra = dict(train_tags_path=train, validation_tags_path=validation, train_tags_sha256=review.sha256_file(train),
                 validation_tags_sha256=review.sha256_file(validation), world_size=1, shards_per_rank=1, seed=71,
                 cache_indexes=[], cache_index_sha256={}, selected_replays=2, selected_owner_frames=20,
                 next_epoch=0, next_group=1, max_groups=None)
    with pytest.raises(ValueError, match="重叠"):
        review.rehearsal_plans(extra, 1)
    validation.write_text("c\n")
    with pytest.raises(ValueError, match="变化"):
        review.rehearsal_plans(extra, 1)
    extra["validation_tags_sha256"] = review.sha256_file(validation)
    plans = [ShardTrainingPlanV1(tmp_path / tag, (ReplayUnitV1(tag, (0,), (10,)),)) for tag in ("a", "b")]
    monkeypatch.setattr(review, "build_training_plan", lambda *args, **kwargs: (plans, extra))
    assert len(review.rehearsal_plans(extra, 1)) == 1
    with pytest.raises(ValueError, match="不足"):
        review.rehearsal_plans(extra, 2)


def test_rehearsal_updates_critic_on_auxiliary_examples():
    from native_runner.training.v4.train_live_offline_rl import fit_critic, join

    critic = torch.nn.Linear(2, 1, bias=False)
    critic.weight.data.zero_()
    data = join([_match(1, 1), _match(2, -1)], torch.device("cpu"))
    data["value"].zero_()
    review = SimpleNamespace(value_input=torch.tensor([[0., 1.]]), returns=torch.tensor([1.]))
    fit_critic(critic, data, epochs=2, lr=0.01, rehearsal=review)
    assert critic.weight[0, 0] == 0 and critic.weight[0, 1] > 0
