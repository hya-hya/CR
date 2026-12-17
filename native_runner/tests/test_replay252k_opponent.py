"""每轮对手监督的时序、缺证、梯度和权重延续。"""

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import opponent
from native_runner.training.replay252k.model import Policy
from native_runner.training.replay252k.train import inputs, opponent_tasks, pack


@pytest.fixture
def cards(monkeypatch):
    names = ["<技能>", "a", "b", "c", "d", "e", "elixir-collector", "elixir-golem", "mirror", "spirit-empress"]
    monkeypatch.setattr(opponent, "costs_for", lambda _: torch.tensor([0, 0, 4, 3, 2, 1, 1, 6, 3, 1, 6]).float())
    return names


def sequence(rows, mobile=False):
    z = np.array([[card, owner, 0 if card == 1 else 99, tick] for card, owner, tick in rows])
    return pack(z, np.array([len(rows)]), mobile, "cpu")


def test_public_upper_bound_caps_before_payment_and_masks_conflicts(cards):
    tasks = opponent_tasks(cards)
    batch = sequence([(2, 1, 100), (3, 2, 156), (3, 1, 380), (2, 1, 380), (2, 1, 381), (5, 2, 600)])
    mana, _, _ = tasks.targets(batch)
    torch.testing.assert_close(mana[0], torch.tensor([-1., 6., 7., 7., 3., -1., -1.]))
    for card, owner in ((7, 1), (8, 2), (9, 1), (10, 1)):
        mana, _, _ = tasks.targets(sequence([(2, 1, 100), (card, owner, 200), (3, 2, 300)]))
        assert mana[0, 2:].tolist() == [-1, -1]


def test_water_rate_changes_and_skill_cost_is_unknown(cards):
    batch = sequence([(2, 1, 2344), (1, 1, 2400), (2, 2, 2428), (2, 1, 4800), (2, 2, 4893)])
    mana, _, _ = opponent_tasks(cards).targets(batch)
    torch.testing.assert_close(mana[0], torch.tensor([-1., 6., 7., 8., 6., 10.]), atol=2e-5, rtol=0)


def test_order_windows_and_unknown_tail(cards):
    rows = [(2, 1, 100), (1, 1, 108), (3, 1, 120), (5, 2, 121), (4, 1, 181),
            (5, 1, 181), (6, 1, 301), (3, 2, 370)]
    for mobile in (False, True):
        batch = sequence(rows, mobile)
        _, recent, future = opponent_tasks(cards).targets(batch)
        assert future[0, 0].tolist() == [-1] * 3
        assert future[0, 1].tolist() == [3, 3, 3]
        i = 4 - int(mobile)
        assert future[0, i].tolist() == [0, 4, 4]
        assert future[0, i + 1].tolist() == [-1] * 3
        assert future[0, i + 2].tolist() == [0, 0, 6]
        assert future[0, i + 3].tolist() == [0, 0, -1]
        assert recent[0, i + 3].tolist() == [6, 5, 4, 3]
        assert recent[0, i].tolist() == [3, 2, -1, -1]
        assert future[0, i + 4:].eq(-1).all()


def test_all_tasks_reach_encoder_and_future_is_not_input(cards):
    tasks = opponent_tasks(cards)
    model = Policy()
    batch = sequence([(2, 1, 100), (3, 2, 118), (4, 1, 132), (5, 1, 160), (3, 2, 300)])
    changed = batch.clone()
    changed[:, 3, 0] = 6
    x = inputs(batch, True)
    assert x.size(-1) == 6 and x[0, 1, 2] == 0
    h = model.encode(x)
    torch.testing.assert_close(h[:, :3], model.encode(inputs(changed, True))[:, :3])
    assert not torch.equal(tasks.targets(batch)[2][:, 2], tasks.targets(changed)[2][:, 2])
    loss, stats = tasks(h, batch, model)
    assert min(stats[1]) > 0
    loss.backward()
    grad = tasks.readout.weight.grad
    assert all(g.abs().sum() > 0 for g in grad.split([1, 4 * 124, 3 * 124]))
    assert model.emb[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="监督缺失"):
        opponent.report(stats * 0)


def test_resume_keeps_auxiliary_weights_and_rejects_wrong_recipe(cards):
    tasks = opponent_tasks(cards, {"weights": {}})
    state = {"opponent": tasks.state_dict(), "opponent_recipe": opponent.RECIPE}
    restored = opponent_tasks(cards, state)
    torch.testing.assert_close(restored.readout.weight, tasks.readout.weight)
    with pytest.raises(ValueError, match="配方"):
        opponent_tasks(cards, dict(state, opponent_recipe={}))


def test_every_epoch_requires_all_three_tasks():
    from native_runner.training.replay252k.train import validate_opponent_record

    for name in ("elixir_upper", "recent_four", "forecast"):
        group = opponent.report(torch.ones(2, 3))
        record = {"epoch": 1, "train_opponent": group, "dev": {
            key: {"opponent": opponent.report(torch.ones(2, 3))} for key in ("mobile", "complete")
        }}
        validate_opponent_record(record)
        group[name]["labels"] = 0
        with pytest.raises(ValueError, match=name):
            validate_opponent_record(record)


def test_forecast_joint_distribution_and_time_order():
    # 四个互斥区间等概率。三个区间分别偏向不同的牌。
    timing = torch.zeros(2, 5, 4, requires_grad=True)
    cards = torch.eye(3).mul(8).expand(2, 5, 3, 3).requires_grad_()
    log_probs = opponent.joint_forecast(timing, cards)
    probs = log_probs.exp()
    torch.testing.assert_close(probs.sum(-1), torch.ones(2, 5, 3))
    torch.testing.assert_close(probs[0, 0, :, 0], torch.tensor([0.75, 0.50, 0.25]))
    assert (probs[..., 1:, 2:] >= probs[..., :-1, 2:]).all()
    assert (probs[..., 1] < 1e-20).all()
    (-log_probs[..., 0, 2].mean()).backward()
    assert timing.grad.abs().sum() > 0 and cards.grad.abs().sum() > 0


def test_forecast_separates_wait_and_card_accuracy():
    timing = torch.zeros(1, 1, 4)
    cards = torch.tensor([[[[5., 0.]] * 3]])
    probs = opponent.joint_forecast(timing, cards)
    future = torch.tensor([[[2, 2, 2]]])
    assert probs.argmax(-1)[0, 0, 0] == 0
    stats = torch.stack(opponent.forecast_diagnostics(probs, future))
    torch.testing.assert_close(stats, torch.tensor([0.75**2, 0.5**2, 0.25**2, 1., 1., 1.]))


def test_upgrade_preserves_old_readout_and_does_not_leak_future(cards):
    old = opponent.OpponentTasks(cards, legacy=True)
    state = {"opponent": old.state_dict(), "opponent_recipe": opponent.LEGACY_RECIPE}
    assert opponent_tasks(cards, state).refinement is None
    tasks = opponent_tasks(cards, state, training=True)
    torch.testing.assert_close(tasks.readout.weight, old.readout.weight)
    policy = Policy()
    history = sequence([(3, 1, 100), (4, 2, 120), (5, 2, 160), (6, 1, 180)])
    other = history.clone()
    other[:, 3, :2] = torch.tensor([2, 1])
    def prior(batch):
        x = inputs(batch, True)
        return tasks.card_prior(policy.encode(x), x, policy)
    torch.testing.assert_close(prior(history)[:, :3], prior(other)[:, :3])
    assert tasks.refinement is not None


def test_new_forecast_updates_timing_and_shared_card_heads(cards):
    tasks = opponent_tasks(cards)
    policy = Policy()
    batch = sequence([(2, 1, 100), (3, 2, 118), (4, 1, 132), (5, 1, 160), (3, 2, 300)])
    hidden = policy.encode(inputs(batch, True))
    loss, _ = tasks(hidden, batch, policy)
    loss.backward()
    for grad in (tasks.refinement[-1].weight.grad[-4:], policy.card[-1].weight.grad, policy.cycle.weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    tasks.eval()
    stats, metrics = tasks(hidden.detach(), batch, policy)
    result = opponent.report(stats, metrics)
    for window in ("1s", "3s", "6s"):
        row = result["forecast"][window]
        assert 0 <= row["timing_brier"] <= 1
        assert row["play_accuracy"] <= row["conditional_card_accuracy"] <= 1


@pytest.mark.parametrize("auxiliary", [False, True])
def test_joint_replay_objective_preserves_task_masks_and_gradients(cards, auxiliary):
    from native_runner.training.replay252k import reinforcement as rl, spells, train, training_core

    torch.manual_seed(47)
    model = Policy(placement_memory=True, rotation_context=True)
    tasks = opponent_tasks(cards, training=True)
    heads = rl.Heads()
    batch = sequence([(2, 1, 100), (3, 2, 156), (3, 1, 222), (2, 2, 270), (4, 1, 380), (5, 2, 600)])
    batch = batch.repeat(3, 1, 1)
    history = inputs(batch, True)
    target = batch[:, 1:, :6].long()
    if auxiliary:
        history[:, 2, 2] = 0
    selected = torch.arange(27).reshape(3, 9) % 4 != 0
    result = torch.tensor([1., 0., -1.])
    table = torch.arange(124) == 3
    params = (*model.parameters(), *tasks.parameters(), *heads.parameters())
    h = model.encode(history)
    pred, ages, enemy = model.predict_encoded(h, history, target[..., 1], target[..., 0])
    aux, stats = tasks(h, batch, model, enemy_ages=enemy, selected=selected[:, :5])
    offline, offline_stats = rl.offline_loss(heads, h, pred, target, result, selected[:, 7])
    expected = aux + offline if auxiliary else train.objective(pred, target) + aux + offline
    spell, spell_stats = spells.spell_loss(pred[1], pred[3], target.masked_fill(~selected[:, 5, None, None], 0), table)
    if auxiliary:
        affected = selected[:, 8, None] & (target[..., 1] == 2) & (torch.arange(target.size(1)) >= 2) & (target[..., 2] > 0)
        labels = (target[..., 2] - 1).masked_fill(~affected, -100)
        masked_loss = torch.nn.functional.cross_entropy(pred[3].flatten(0, 1), labels.flatten(), reduction="sum")
        expected = expected + masked_loss / affected.sum()
    expected = expected + spell
    if not auxiliary:
        expected = expected + .1 * train.spatial_marginal_loss(pred[3], target[..., 2])
    expected = expected + .2 * train.discovery_loss(pred[1], target.masked_fill(~selected[:, 6, None, None], 0), ages)
    actual = training_core.ops().replay_objective(
        history, target, selected, result, None, None, tasks.targets(batch),
        dict(model.named_parameters()), dict(tasks.named_parameters()), dict(heads.named_parameters()),
        table, *spells.loss_settings(table.device), opponent.RECIPE["weights"], opponent.RECIPE["residual_scale"],
        rl.RECIPE["awr_weight"], rl.RECIPE["value_weight"], 1., .1, .2, False, auxiliary,
    )
    torch.testing.assert_close(actual, [expected, stats, offline_stats, spell_stats], rtol=0, atol=0)
    observed = torch.autograd.grad(actual[0], params, allow_unused=True)
    reference = torch.autograd.grad(expected, params, allow_unused=True)
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_frozen_parent_anchor_matches_conditional_kl_and_excludes_supplements(cards):
    from copy import deepcopy
    from native_runner.training.replay252k import quality, reinforcement as rl, spells, training_core

    torch.manual_seed(17)
    model = Policy(placement_memory=True, confidence=True)
    teacher = deepcopy(model)
    with torch.no_grad():
        model.card[-1].bias[2] += 1
        model.other[-1].bias[-1] += 2
    tasks = opponent_tasks(cards, training=True)
    heads = rl.OfflineCritic()
    batch = sequence([(2, 1, 100), (3, 2, 156), (3, 1, 222), (2, 2, 270)]).repeat(2, 1, 1)
    history = inputs(batch, True)
    history[0, 2, 2] = 0
    target = batch[:, 1:, :6].long()
    table = torch.arange(124) == 3
    args = (history, target, torch.ones(2, 9, dtype=torch.bool), torch.tensor([1., -1.]),
            None, None, tasks.targets(batch), dict(model.named_parameters()), dict(tasks.named_parameters()),
            dict(heads.named_parameters()), table, *spells.loss_settings(table.device), opponent.RECIPE["weights"],
            opponent.RECIPE["residual_scale"], quality.POST["awr_weight"], .1, 1., 0., .3, False, False, 1, .1)
    objective = training_core.ops().replay_objective
    base = objective(*args)[0]
    actual = objective(*args, dict(teacher.named_parameters()), quality.POST["anchor_weight"])
    pred, _ = model.predict(history, target[..., 1], target[..., 0])
    with torch.no_grad():
        # 父模型只计算主批。把补充行带进前向会改变 CPU 矩阵归约顺序，干扰 KL 数值对照。
        ref, _ = teacher.predict(history[:1], target[:1, :, 1], target[:1, :, 0])
    own = target[0, :, 1] == 2
    terms = [torch.nn.functional.kl_div(pred[i][0, own].log_softmax(-1),
                                       ref[i][0, own].log_softmax(-1), log_target=True, reduction="sum")
             for i in (1, 3)]
    expected = base + quality.POST["anchor_weight"] * sum(terms) / own.sum()
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(actual[4], torch.stack([own.sum(), *terms]).double())
    parameter = model.emb[0].weight
    grad = torch.autograd.grad(expected, parameter, retain_graph=True)[0]
    actual[0].backward()
    torch.testing.assert_close(parameter.grad, grad)
    assert all(p.grad is None for p in teacher.parameters())
    with pytest.raises(RuntimeError, match="父策略"):
        objective(*args, None, .25)
