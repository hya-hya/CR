"""FL Royale 训练策略和无缓存端上策略的逐决策等价性。"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from fl_royale import reward_baseline, rewards, training
from fl_royale.hog26_deck import DECK
from fl_royale.on_device.python import replay_policy, skill_policy
from native_runner.contracts import FrozenMapping
from native_runner.training.replay252k import model, neural, reinforcement, skills


@pytest.fixture(scope="module")
def weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(327)
        policy = model.Policy(placement_memory=True, rotation_context=True)
        heads = reinforcement.Heads()
        heads.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True)
        heads.forms = skills.Forms()
        # 初始化时为零的输出层也需要参与差异检查。
        with torch.no_grad():
            for p in heads.parameters():
                if not torch.count_nonzero(p):
                    p.normal_(std=0.1)
    return dict(ids=np.arange(122), **{k: v.numpy() for m in (policy, heads) for k, v in m.state_dict().items()})


def test_reward_scores_and_gradient(weights):
    class Reference(rewards.TowerPolicy):
        board_features = replay_policy.Hog26Policy.board_features
        event_features = replay_policy.Hog26Policy.event_features
        card_scores = replay_policy.Hog26Policy.card_scores
        tower_scores = replay_policy.Hog26Policy.tower_scores

    current, reference = rewards.TowerPolicy(weights), Reference(weights)
    for p in (current, reference):
        p.rng = np.random.default_rng(731)
    board = np.array([130, 130, 2, 3, 4, 5] + [4000] * 12 + [0] * 64, np.int32)
    extra = np.zeros(112, np.int32)
    extra[:7] = [1, 2, 1, 0, 2, 3, 4]
    for i in range(48):
        # 覆盖连续等待、仅对方出牌、双方同拍出牌、塔血和上限分别变化。
        if i in (5, 14):
            for p in (current, reference):
                p.append(8, 1, 0, 130 + i)
                if i == 14:
                    p.append(2, 2, 156, 130 + i)
        board[0] = 130 + i
        board[1] = board[0] - current.tick
        if i == 8:
            board[18] = 1
        if i == 11:
            board[19] = 1200
        if i == 18:
            board[8] -= 100
        if i == 26:
            board[14] += 200
        if i == 28:
            board[51] = 700
        if i == 34:
            board[5] = 7
        if i >= 36:
            board[18] = i % 5
        cards = [2, 4] if i < 32 else [2, 3, 4]
        extra[15] = i % 2
        extra[20] = i * 100
        results = []
        for p in (current, reference):
            p.last_frame = int(board[0])
            gate, scores, z = p.scores(board, 62000 + i, cards)
            joint, context, _ = skill_policy.scores(p, board, extra, cards, gate, scores, z)
            choice = p.sample_joint(joint, context)
            p.trace.append(p.last_frame, joint, choice, context)
            results.append((gate, scores, z, joint, context, choice))
        for actual, expected in zip(*results, strict=True):
            np.testing.assert_array_equal(actual, expected)
    assert current.rng.bit_generator.state == reference.rng.bit_generator.state
    assert current.decisions == reference.decisions == 48


def test_only_valid_immutable_masks_are_reused():
    rows = [[False] * 18 for _ in range(32)]
    rows[0][0] = True
    entry = FrozenMapping({"row_major": rows})
    first = replay_policy._legal_mask(entry)
    assert not first.flags.writeable and replay_policy._legal_mask(entry) is first
    mutable = {"row_major": rows}
    assert replay_policy._legal_mask(mutable)[0]
    rows[0][0] = False
    with pytest.raises(ValueError, match="合法格"):
        replay_policy._legal_mask(mutable)
    with pytest.raises(ValueError, match="形状"):
        replay_policy._legal_mask(FrozenMapping({"row_major": rows[:-1]}))


def test_runtime_mask_reuses_only_frozen_grid():
    from native_runner.battle_env import BattleEnvV1

    env = object.__new__(BattleEnvV1)
    env._runtime_placement_cache = {}
    fields = {
        "visible_card_id": 2,
        "effective_card_id": 2,
        "native_effective_card_id": 2,
        "effective_cost": 2.0,
        "form_code": 0,
        "native_form_code": 0,
        "hold_slack_affordable": False,
    }
    rows = [[False] * 18 for _ in range(32)]
    base = {"row_major": rows}
    frozen = FrozenMapping(base)
    empty = env._cached_runtime_placement_entry(frozen, **fields)
    assert not empty[1] and env._cached_runtime_placement_entry(frozen, **fields) is empty
    assert not env._cached_runtime_placement_entry(base, **fields)[1]
    rows[-1][-1] = True
    assert env._cached_runtime_placement_entry(base, **fields)[1]
    assert env._cached_runtime_placement_entry(FrozenMapping(base), **fields)[1]
    assert not env._cached_runtime_placement_entry(frozen, **fields)[1]


def test_tower_change_and_time_credit():
    row = {
        "terminal_tick": 500,
        "student_owner": 0,
        "audit": {
            "max_hp": [100] * 6,
            "tower_hp": [[0, [100] * 6], [160, [100] * 5 + [40]], [300, [100, 40, 100, 100, 100, 40]]],
        },
    }
    ticks = np.arange(training.FIRST, row["terminal_tick"])
    credit, stats = rewards.tower_returns(row, ticks)
    assert stats["changes"] == 2 and stats["total"] == pytest.approx(0.0)
    assert credit[29] > credit[0] > 0 and credit[30] < 0
    assert credit[169] == pytest.approx(-0.2 * rewards.BETA)
    assert (credit[170:] == 0.0).all()
    np.testing.assert_allclose(rewards.tower_returns(dict(row, student_owner=1), ticks)[0], -credit)
    row["audit"]["tower_hp"].pop()
    credit, stats = rewards.tower_returns(row, ticks)
    assert stats["total"] == pytest.approx(0.2 * rewards.BETA)
    assert stats["changes"] == 1 and (credit[30:] == 0).all()


def test_tower_returns_include_actual_terminal_damage():
    end = 500
    row = {
        "terminal_tick": end,
        "student_owner": 0,
        "audit": {"max_hp": [100] * 6, "tower_hp": [[0, [100] * 6], [190, [100] * 5 + [40]], [end, [100] * 5 + [0]]]},
    }
    expected = np.zeros(end - training.FIRST)
    expected[59] = rewards.BETA * 0.6 / 3
    expected[-1] = rewards.BETA * 0.4 / 3
    for i in range(len(expected) - 2, -1, -1):
        expected[i] += np.exp(-1 / rewards.TRACE_TICKS) * expected[i + 1]
    decisions = np.array([130, 189, 190, 250, end - 1])
    credit, stats = rewards.tower_returns(row, decisions)
    np.testing.assert_allclose(credit, expected[decisions - training.FIRST], atol=1e-15)
    assert stats["changes"] == 2 and stats["total"] == pytest.approx(rewards.BETA / 3)
    with pytest.raises(ValueError, match="时间线"):
        rewards.tower_returns(row, np.array([end]))


def test_baseline_uses_only_pre_decision_towers_and_observed_phase():
    row = {
        "terminal_tick": 4000,
        "result": "win",
        "student_owner": 0,
        "audit": {
            "max_hp": [120, 100, 100] * 2,
            "tower_hp": [
                [0, [120, 100, 100] * 2],
                [200, [120, 95, 100, 120, 100, 100]],
                [300, [120, 95, 100, 120, 70, 100]],
                [400, [120, 0, 100, 120, 1, 100]],
                [3700, [120, 0, 100, 120, 0, 80]],
                [4000, [120, 0, 100, 0, 0, 80]],
            ],
        },
    }
    ticks = [130, 199, 200, 299, 300, 400, 3599, 3600, 3699, 3700, 3999]
    basis = reward_baseline.decision_features(row, ticks)
    reverse = reward_baseline.decision_features(dict(row, student_owner=1), ticks)
    np.testing.assert_allclose(basis.sum(1), 1)
    assert np.all(basis >= 0) and (np.count_nonzero(basis, axis=1) <= 4).all()
    np.testing.assert_allclose(reverse.reshape(-1, 2, 5), basis.reshape(-1, 2, 5)[:, :, ::-1])
    gaps = basis @ np.tile(reward_baseline.KNOTS, 2)
    np.testing.assert_allclose(gaps, [0, 0, -0.05, -0.05, 0.25, -0.4, -0.4, -0.4, -0.4, 0.2, 0.2])
    np.testing.assert_allclose(basis[:, 5:].sum(1), (np.asarray(ticks) - 130) / (5999 - 130))
    for tick in (129, 4000, 300.5):
        with pytest.raises(ValueError, match="时间线"):
            reward_baseline.decision_features(row, [tick])
    row["audit"]["tower_hp"][-2][0] = 3600
    changed = reward_baseline.decision_features(row, [3599, 3600])
    np.testing.assert_allclose(changed @ np.tile(reward_baseline.KNOTS, 2), [-0.4, 0.2])
    row["terminal_tick"] = 6100
    with pytest.raises(ValueError, match="时间线"):
        reward_baseline.decision_features(row, [6000])
    row["audit"]["tower_hp"][1][1][0] = float("nan")
    with pytest.raises(ValueError, match="六塔"):
        reward_baseline.fit_stratum([row] * 4, 2)


def test_baseline_excludes_entire_worker_and_other_side():
    rows = [
        {
            "student_owner": i % 2,
            "result": result,
            "terminal_tick": 500,
            "audit": {"max_hp": [100] * 6, "tower_hp": [[0, [100] * 6], [300, [100] * 5 + [50]]]},
        }
        for i, result in enumerate(["win", "loss", "draw", "draw", "loss", "win", "win", "win"])
    ]
    first, stats = reward_baseline.fit_stratum(rows, 4)
    assert stats["windows"] == 74 * 8
    np.testing.assert_allclose(first[0, 0], 0.0, atol=1e-15)
    np.testing.assert_equal(first[0, 1], 1.0)
    rows[0]["result"] = "loss"
    rows[2]["audit"]["tower_hp"][1][0] = 400
    rows[5]["result"] = "loss"
    second, _ = reward_baseline.fit_stratum(rows, 4)
    np.testing.assert_array_equal(first[0, 0], second[0, 0])
    assert not np.array_equal(first[1, 0], second[1, 0])
    assert not np.array_equal(first[0, 1], second[0, 1])
    # 未观测到落后局面，相应端点回落到其他组同侧的每局均值。
    np.testing.assert_array_equal(second[1, 0, [0, 1, 5, 6]], -0.5)
    for span in (0, 3, 8):
        with pytest.raises(ValueError, match="采集组"):
            reward_baseline.fit_stratum(rows, span)
    with pytest.raises(ValueError, match="同阵营"):
        reward_baseline.fit_stratum(rows[:2], 1)


@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("mode", ["base", "zero", "active"])
def test_conditional_gradients_against_autograd(weights, confirmed, mode):
    """独立对联合对数概率求导，核对等待、仅技能、选牌、条件落点与两路回报。"""
    branch = {}
    if mode != "base":
        rng = np.random.default_rng(17)
        extra = {k: rng.normal(0, 0.05, shape).astype(np.float32) for k, shape in rewards.EXTRA_SHAPES.items()}
        if mode == "zero":
            for k, v in extra.items():
                if k.endswith(".2.weight"):
                    v.fill(0)
        weights = dict(weights, **extra)
        branch = {k: torch.from_numpy(v).double().requires_grad_() for k, v in extra.items()}

    def perturbation(x, name):
        if not branch:
            return 0
        first, bias, last = skill_policy.residual_shapes(name)
        h = torch.nn.functional.silu(branch[first] @ torch.from_numpy(x).double() + branch[bias])
        residual = branch[last] @ h
        # 保持同一组已采样的分数，独立对计算图求局部导数。
        return residual - residual.detach()

    policy = rewards.TowerPolicy(weights)
    row = {
        "terminal_tick": 200,
        "student_owner": 0,
        "decisions": 5,
        "audit": {
            "max_hp": [100] * 6,
            "tower_hp": [[0, [100] * 6], [162, [100] * 5 + [50]]],
            "sides": [
                {
                    "ability_requests": [[135, 33]],
                    "ability_executed": [[135, 33, 136, 136, ["charge_consumed"]]] if confirmed else [],
                    "queued": [[145, 146, 3], [165, 166, 1], [195, 201, 3]],
                    "plays": [[146, 145, 3], [166, 165, 1]],
                    "targets": [561, 561],
                },
                {},
            ],
        },
    }
    rng = np.random.default_rng(201)
    ticks = np.array([130, 135, 145, 165, 195])
    credit, _ = rewards.tower_returns(row, ticks)
    decision = torch.zeros(rewards.DECISION_SHAPE, dtype=torch.float64, requires_grad=True)
    place = torch.zeros(rewards.PLACE_SHAPE, dtype=torch.float64, requires_grad=True)
    design = reward_baseline.decision_features(row, ticks)
    coefficients = np.column_stack((design[:, [2, 4, 7, 9]], credit))
    losses = [0.0] * coefficients.shape[1]
    for i, (tick, chosen) in enumerate(zip(ticks, (0, 1, 5, 3, 5), strict=True)):
        scene = rng.standard_normal(64).astype(np.float32)
        scores = np.full(124, -np.inf, np.float32)
        cards = [] if i == 1 else [2, 3, 5, 6]
        legal = [0, 1, *cards]
        scores[legal] = rng.standard_normal(len(legal))
        if i == 2:
            scores[cards] -= 1000
        policy.last_frame = int(tick)
        policy.trace.append(int(tick), scores, chosen, scene)
        out = decision @ torch.from_numpy(np.append(scene, 1.0)) + perturbation(scene, "decision_residual")
        normal = torch.from_numpy(scores[cards]).double()
        log_card = (normal + out[np.add(cards, 3).astype(int)]).log_softmax(0)
        joint = torch.cat(
            (out[0:1] * 0 + float(scores[0]), out[1:2] + float(scores[1]), out[0] + log_card + normal.logsumexp(0))
        )
        logp = joint.log_softmax(0)[legal.index(chosen)]
        if chosen >= 2:
            hidden = rng.standard_normal(96).astype(np.float32)
            grid = rng.standard_normal(576).astype(np.float32)
            grid[1::2] = -np.inf
            policy.record_cell(grid, 14, hidden)
            residual = place @ torch.from_numpy(np.append(hidden, 1.0)) + perturbation(hidden, "place_residual")
            logp = logp + (torch.from_numpy(grid) + residual).log_softmax(0)[14]
            hidden.fill(0)
            grid.fill(0)
        scene.fill(0)
        scores.fill(0)
        if tick != 195 and (chosen != 1 or confirmed):
            for j, factor in enumerate(coefficients[i]):
                losses[j] += factor * logp
    used, planes = policy.finish(row)
    np.testing.assert_array_equal(used, [2, 4, 7, 9])
    assert row["trained_decisions"] == 3 + confirmed
    assert row["placement_decisions"] == 2
    for i in range(len(losses)):
        grads = torch.autograd.grad(losses[i], (decision, place, *branch.values()), retain_graph=True)
        np.testing.assert_allclose(planes[i], np.concatenate([g.numpy().ravel() for g in grads]), atol=1e-12)
        assert np.all(planes[i, rewards.SPLIT : rewards.SIZE].reshape(rewards.PLACE_SHAPE)[1::2] == 0)
    for key in branch:
        assert bool(np.any(planes[:, rewards.EXTRA_SLICES[key]])) == (mode == "active" or key.endswith(".2.weight"))
    row["audit"]["sides"][0]["queued"][0][2] = 8
    with pytest.raises(ValueError, match="入队"):
        policy.finish(row)


def test_reject_invalid_samples(weights):
    policy = rewards.TowerPolicy(weights)
    scores = np.full(124, -np.inf, np.float32)
    scores[0] = 0
    scene = np.ones(64, np.float32)
    with pytest.raises(ValueError, match="非法动作"):
        policy.trace.append(130, scores, 2, scene)
    with pytest.raises(ValueError, match="四槽"):
        policy.trace.append(130, np.zeros_like(scores), 3, scene)
    policy.trace.append(131, scores, 0, scene)
    with pytest.raises(ValueError, match="重复"):
        policy.trace.append(131, scores, 0, scene)
    with pytest.raises(ValueError, match="落点"):
        policy.record_cell(np.full(576, -np.inf), 2, np.ones(96))


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("expanded", [True, False])
def test_shared_gradient_matches_cross_fitted_advantages(uniform, weights, expanded):
    from fl_royale.reward_worker import apply_gradient

    rng = np.random.default_rng(103)
    batch = rewards.GradientBatch(2, 4, expanded=expanded)
    rows = [
        {
            "seed": 130 + i,
            "opponent": "hog26",
            "student_owner": i % 2,
            "result": "loss" if uniform else result,
            "decisions": 10,
            "trained_decisions": 10,
            "placement_decisions": 2,
            "terminal_tick": 500,
            "audit": {"max_hp": [100] * 6, "tower_hp": [[0, [100] * 6], [200 + i, [100] * 5 + [50]]]},
        }
        for i, result in enumerate(["win", "loss", "draw", "win", "loss", "win", "loss", "win"])
    ]
    pairs = rng.normal(size=(8, 3, batch.size)) * 0.01
    if uniform:
        pairs *= 0.01

    for i, (row, pair) in enumerate(zip(rows, pairs, strict=True)):
        batch.add(i, row, np.array([0, 2] if i % 2 else [2, 4]), pair)
    delta, stats = batch.update(rows)
    assert (stats["terminal_norm"] == 0) == uniform and stats["shaping_norm"] > 0
    scores = np.array([training.REWARD[r["result"]] for r in rows])
    signals = []
    for i, score in enumerate(scores):
        others = [j for j in range(8) if j % 2 == i % 2 and j // 4 != i // 4]
        # 逐拍展开的独立岭回归，核对区间统计、留组估计和两头共用的优势。
        design = np.vstack([reward_baseline.decision_features(rows[j], np.arange(130, 500, 5)) for j in others])
        target = np.repeat(scores[others], 74)
        prior = reward_baseline.PRIOR_WINDOWS
        expected = np.linalg.solve(
            design.T @ design + np.eye(10) * prior, target @ design + prior * np.mean(scores[others])
        ).clip(-1, 1)
        indices = [0, 2] if i % 2 else [2, 4]
        signals.append((score - expected[indices]) @ pairs[i, :2] + pairs[i, 2])
    exact = np.mean(signals, axis=0)
    norm = np.linalg.norm(exact)
    assert stats["gradient_norm"] == pytest.approx(norm)
    flat = np.concatenate(
        [
            np.column_stack((delta[w], delta[b])).ravel()
            for b, w in ((rewards.BIAS, rewards.WEIGHT), (rewards.PLACE_BIAS, rewards.PLACE_WEIGHT))
        ]
    )
    if expanded:
        flat = np.concatenate((flat, *(delta[k].ravel() for k in rewards.EXTRA_SHAPES)))
    assert np.hypot(stats["decision_norm"], stats["placement_norm"]) == pytest.approx(norm)
    np.testing.assert_allclose(flat, rewards.STEP * exact / max(1.0, norm), atol=1e-11, rtol=1e-7)
    base = {k: torch.from_numpy(weights[k]) for k in rewards.PARAMETERS}
    state = {"rl_heads": base}
    if expanded:
        state["policy_expansion"] = skills.EXPANSION
        base.update({k: torch.zeros(shape) for k, shape in rewards.EXTRA_SHAPES.items()})
    updated, changes = apply_gradient(state, delta)
    assert changes["updated_parameters"] == list(base)
    actual = torch.cat([(updated[k].double() - base[k]).flatten() for k in base]).norm()
    assert float(actual) == pytest.approx(changes["applied_l2"])
    assert abs(changes["applied_l2"] - np.linalg.norm(flat.astype(float))) <= changes["rounding_l2"]
    with pytest.raises(ValueError, match="重复"):
        batch.add(0, rows[0], np.array([2, 4]), pairs[0])
    with pytest.raises(ValueError, match="不一致"):
        batch.update(rows[::-1])
    rows[0]["audit"]["tower_hp"][1][0] += 1
    with pytest.raises(ValueError, match="不一致"):
        batch.update(rows)


def test_fork_shares_both_gradient_channels_and_receipts():
    # 在独立单线程解释器复现调度器的先分叉后初始化 GPU 顺序。
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import multiprocessing as mp
import numpy as np
from fl_royale import rewards

batch = rewards.GradientBatch(2, 1)
def row(i):
    return dict(opponent="hog26", seed=12+i, student_owner=i, result="win", decisions=5, trained_decisions=5, placement_decisions=1)
def write(i):
    batch.add(i, row(i), np.array([2]), np.full((2, rewards.SIZE), i+1, np.float64))
jobs = [mp.get_context("fork").Process(target=write, args=(i,)) for i in (0, 1)]
for job in jobs:
    job.start()
for i, job in enumerate(jobs):
    job.join(10)
    assert job.exitcode == 0
    assert np.array_equal(batch.receipts[i], batch.receipt(row(i)))
    assert np.all(batch.sums["hog26"][i, i, [2, -2, -1]] == i+1)
    assert not batch.sums["hog26"][i, 1-i].any()
""",
        ],
        check=True,
        timeout=30,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
    )


@pytest.mark.parametrize("outcome", ["win", "draw", "loss"])
def test_zero_gradient_preserves_all_parameters(weights, outcome):
    from fl_royale.reward_worker import apply_gradient

    batch = rewards.GradientBatch(2, 2)
    rows = [
        {
            "seed": i + 1,
            "opponent": "hog26",
            "student_owner": i % 2,
            "result": outcome,
            "decisions": 3,
            "trained_decisions": 3,
            "placement_decisions": 1,
            "terminal_tick": 150,
            "audit": {"max_hp": [100] * 6, "tower_hp": [[0, [100] * 6]]},
        }
        for i in range(4)
    ]
    for i, row in enumerate(rows):
        batch.add(i, row, np.array([2]), np.stack((np.ones(rewards.SIZE), np.zeros(rewards.SIZE))))
    delta, metrics = batch.update(rows)
    assert metrics["gradient_norm"] == 0
    parent = {k: torch.from_numpy(weights[k]) for k in rewards.PARAMETERS}
    updated, changes = apply_gradient({"rl_heads": parent}, delta)
    assert all(updated[k] is v for k, v in parent.items())
    assert not changes["updated"] and not changes["updated_parameters"] and changes["applied_l2"] == 0


def test_interval_moments_match_every_tick_and_ignore_post_limit_damage():
    rows = []
    for i in range(12):
        end = [131, 298, 6000, 6110][i % 4]
        timeline = [[0, [100] * 6], [96, [100] * 5 + [98]], [99, [100] * 5 + [96]]]
        if end > 131:
            timeline.append([170 + i, [100, 93 - i, 100, 100, 100, 89]])
        timeline.append([end, [100, 0, 100, 100, 100, 70]])
        rows.append(
            {
                "student_owner": i % 2,
                "result": ["draw", "win", "loss"][i % 3],
                "terminal_tick": end,
                "audit": {"max_hp": [100] * 6, "tower_hp": timeline},
            }
        )
    coefs, diag = reward_baseline.fit_stratum(rows, 4)
    design = [
        reward_baseline.decision_features(r, np.arange(training.FIRST, min(training.LIMIT, r["terminal_tick"]), 5))
        for r in rows
    ]
    scores = np.array([training.REWARD[r["result"]] for r in rows])
    errors = []
    for i, x in enumerate(design):
        other = [j for j in range(len(rows)) if i % 2 == j % 2 and i // 4 != j // 4]
        a = np.concatenate([design[j] for j in other])
        b = np.repeat(scores[other], [len(design[j]) for j in other])
        prior = reward_baseline.PRIOR_WINDOWS
        coef = np.linalg.solve(a.T @ a + prior * np.eye(a.shape[1]), a.T @ b + prior * scores[other].mean())
        np.testing.assert_allclose(coefs[i // 4, i % 2], coef.clip(-1, 1), atol=1e-12, rtol=0)
        errors.extend((x @ coef.clip(-1, 1) - scores[i]) ** 2)
    assert diag["windows"] == len(errors)
    assert diag["state_mse"] == pytest.approx(np.mean(errors), abs=1e-12)


@pytest.mark.parametrize("owner", [0, 1])
def test_reward_clock_starts_with_verified_empty_world(monkeypatch, weights, owner):
    from types import SimpleNamespace as NS

    from fl_royale.reward_audit import BattleAudit
    from fl_royale.student_batch import BatchedPolicy
    from native_runner.training.v4 import parallel_fl16

    clocks = []

    class Teacher:
        def __init__(self, *args, **kwargs):
            pass

        def decide(self, obs, ready):
            clocks.append((obs[1 - owner].tick, ready))
            return {1 - owner: ()}

        def close(self):
            pass

    monkeypatch.setattr(parallel_fl16, "Actors", Teacher)
    ids = weights["ids"].copy()
    ids[:8] = DECK
    student = BatchedPolicy(dict(weights, ids=ids))
    deck = [{"cardId": card, "deckSlot": i, "handIndex": i % 4, "cardParameter": 0} for i, card in enumerate(DECK)]
    raw = {
        "ok": True,
        "truncated": False,
        "players": [{"owner": i, "elixirRaw": 60000, "hand": deck[:4], "deck": deck} for i in (0, 1)],
        "objects": [
            {"owner": side, "x": x, "y": y, "cardId": -1, "hp": 100, "maxHp": 100, "nativeObjectId": i + 1}
            for i, (side, x, y) in enumerate(student.towers)
        ],
        "count": 6,
        "crownsRaw": [0, 0],
    }
    native = NS(
        training_evidence={"initial_tick": 0},
        policies={},
        prepare_training_match=lambda match: match,
        verify_training_result=lambda: True,
    )
    env = NS(native=native, raw_observation=raw)
    towers = [NS(entity_id=i, owner=i // 3, hitpoints=100, max_hitpoints=100) for i in range(6)]
    players = [NS(owner=i, elixir_exact=6) for i in (0, 1)]

    def observations(tick):
        raw["tick"] = tick
        if tick == 131:
            raw["players"][1 - owner]["hand"][0] = deck[4]
        env.raw_observation = dict(raw)
        terminal = NS(ended=tick == 137, winner=None)
        return {
            side: NS(tick=tick, players=players, towers=towers, truncated=False, events=[], terminal=terminal)
            for side in (0, 1)
        }

    env.reset = lambda **kwargs: (observations(0), {})
    env.observe_all = lambda: observations(raw["tick"])
    env.observe = lambda owner, **kwargs: observations(raw["tick"])[owner]
    env.step = lambda *args, **kwargs: (
        observations(raw["tick"] + 1),
        {},
        {"__all__": raw["tick"] == 137},
        {"__all__": False},
        {},
    )

    def policy_environment(capture, _):
        policy_env = NS(step=lambda *args, **kwargs: (observations(capture.observe()["tick"]),))
        return policy_env, observations(capture.observe()["tick"])

    env._placement_mask_cache = {}
    env._runtime_placement_cache = {}
    env._tower_state = None
    monkeypatch.setattr(training, "policy_environment", policy_environment)

    def act(obs, *args, **kwargs):
        scores = np.full(124, -np.inf, np.float32)
        scores[0] = 0
        student.trace.append(obs.tick, scores, 0, np.zeros(64, np.float32))
        return training.wait_action(owner, 1)

    student.native_action = act
    row = training.reward_game(env, 123, owner, student=student, audit=BattleAudit(), opponent="hog26")
    assert row["first_frame"] == 5
    assert row["windows"] == 2 and clocks == [(t, t >= 90) for t in range(5, 137, 5)]
    assert student.trace.actions()[:, 0].tolist() == [130, 135]
    assert student.opponent.complete and student.opponent.tick == 135
    assert student.opponent.revealed == {DECK[0]}
    assert student.opponent.upper_raw == 60000 + student.opponent.clock[135] - 30000
    assert not native.policies
    native.training_evidence["initial_tick"] = 90
    with pytest.raises(ValueError, match="零拍"):
        training.reward_game(env, 123, owner, student=student, audit=BattleAudit(), opponent="hog26")


def test_phone_frames_use_only_the_owners_native_receipts(monkeypatch):
    from types import SimpleNamespace as NS

    from native_runner.native_types import HandAction

    hand = HandAction(1, 2, 3500, 10500)
    receipt = {"executeTick": 7, "queuedTick": 5}

    def policy_environment(capture, _):
        def step(actions, **kwargs):
            assert actions == {1: ("play",)}
            assert capture.queue_hand_action_at(hand) is receipt
            return ({1: NS(tick=capture.observe()["tick"])},)

        return NS(step=step), {1: NS(tick=5)}

    monkeypatch.setattr(training, "policy_environment", policy_environment)
    audit = NS(_placement_mask_cache={}, _runtime_placement_cache={}, _tower_state=None)
    frames = training.PolicyFrames({"tick": 5}, {}, 1, audit)
    frames.actions = ("play",)
    with pytest.raises(ValueError, match="连续"):
        frames.advance({"tick": 6}, [])
    assert frames.advance({"tick": 10}, [(hand, receipt)]).tick == 10
    with pytest.raises(ValueError, match="参数"):
        frames.advance({"tick": 15}, [(HandAction(0, 2, 3500, 10500), receipt)])


def test_cross_deck_baseline_and_gradient_isolation():
    """两个强弱相反的卡组不能互相污染。全负仍然保留有效塔血奖励。"""
    batch = rewards.GradientBatch(3, 4)
    rows = []
    for i in range(12):
        name = "xbow" if i % 4 >= 2 else "hog26"
        row = {
            "opponent": name,
            "student_owner": i % 2,
            "result": "loss" if name == "xbow" else "win",
            "terminal_tick": 200 if name == "xbow" else 300,
            "audit": {"max_hp": [100] * 6, "tower_hp": [[0, [100] * 6]]},
        }
        planes = np.zeros((2, rewards.SIZE))
        planes[0, 0] = 1 if name == "hog26" else -1
        if name == "xbow":
            planes[1, 1] = 0.5
        batch.add(i, row, np.array([2]), planes)
        rows.append(row)
    delta, stats = batch.update(rows)
    assert stats["terminal_norm"] == 0
    assert stats["shaping_norm"] == pytest.approx(0.25)
    assert delta[rewards.WEIGHT][0, 1] == pytest.approx(rewards.STEP * 0.25)
    assert stats["baseline"]["state_mse"] < 1e-12
    assert stats["baseline"]["windows"] == 6 * (14 + 34)
    assert stats["baseline"]["by_opponent"]["xbow"]["windows"] == 6 * 14
    original, _ = reward_baseline.fit(rows, 4)
    rows[2]["result"] = "win"
    changed, _ = reward_baseline.fit(rows, 4)
    np.testing.assert_array_equal(original["hog26"], changed["hog26"])
    np.testing.assert_array_equal(original["xbow"][0], changed["xbow"][0])
    assert not np.array_equal(original["xbow"][1], changed["xbow"][1])
    rows[2]["opponent"] = "hog26"
    with pytest.raises(ValueError, match="配额"):
        reward_baseline.fit(rows, 4)

def test_expansion_is_reproducible_and_preserves_old_weights(weights):
    heads = {k: torch.from_numpy(v) for k, v in weights.items() if k.startswith("forms.")}
    original = {"skill_version": skills.VERSION, "rl_heads": heads}
    before = torch.random.get_rng_state()
    first = skills.expand(original, "1" * 64)
    assert torch.equal(before, torch.random.get_rng_state())
    second = skills.expand(original, "1" * 64)
    assert skills.expand(first, "2" * 64) is first
    assert first["expansion_parent_sha"] == "1" * 64
    assert set(first["rl_heads"]) - set(heads) == set(rewards.EXTRA_SHAPES)
    for key, value in first["rl_heads"].items():
        assert torch.equal(value, second["rl_heads"][key])
        if key in heads:
            assert value is heads[key]
        elif key.endswith(".2.weight"):
            assert not torch.count_nonzero(value)
        else:
            assert torch.count_nonzero(value)
    extra = {k: first["rl_heads"][k].numpy() for k in rewards.EXTRA_SHAPES}
    assert replay_policy.Hog26Policy(dict(weights, **extra)).expanded
    for key in extra:
        bad = {k: v for k, v in extra.items() if k != key}
        with pytest.raises(ValueError, match="扩容"):
            replay_policy.Hog26Policy(dict(weights, **bad))
        with pytest.raises(ValueError, match="扩容"):
            replay_policy.Hog26Policy(dict(weights, **{**extra, key: extra[key][:-1]}))
