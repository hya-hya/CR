"""验证并行排程、尾批、双策略阵营以及增量因果编码。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_runner.tests.test_replay252k_duel import DECKS, RUNTIME
from native_runner.training.replay252k import batch_games, duel, round_games, volume


def test_parallel_schedule(tmp_path, monkeypatch):
    # 只检查排程，不连接设备或进行训练。
    batches = []
    players = {role: SimpleNamespace(model=role, heads=None, info={}) for role in ("hog", "general")}

    def play(actor, matches, update, *, rows):
        assert rows is None and update is None
        batches.append(len(matches))
        games = []
        for match, owner in matches:
            game = dict(seed=match.seed, reason="native_draw", result=[0, 0], executed=2, ticks=300)
            if owner != -1:
                assert actor.participants == [("general", None), ("hog", None)]
                assert (match.deck0, match.deck1)[owner] == duel.HOG
                game.update(hog_owner=owner, deck=(match.deck0, match.deck1)[1 - owner])
            games.append(game)
        return games, None, {}

    monkeypatch.setattr(batch_games, "BatchActor", lambda width, participants: SimpleNamespace(participants=participants))
    arena = SimpleNamespace(width=round_games.PARALLEL["width"], play=play)
    rng = np.random.default_rng(17)
    cross = round_games.evaluate_cross(tmp_path, 1, volume.EVAL_GAMES, arena, RUNTIME, players, DECKS, rng)
    assert batches == [1024, 1024]
    assert cross["matches"] == 2048
    assert cross["transfer"] is None
    games = list(volume.read(tmp_path, cross["journal"], "duel-1.jsonl.gz"))
    assert len({g["seed"] for g in games}) == 1024
    for a, b in zip(games[::2], games[1::2], strict=True):
        assert (a["hog_owner"], b["hog_owner"]) == (0, 1)
        assert (a["seed"], a["deck"]) == (b["seed"], b["deck"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.no_grad()
def test_incremental_causal_prefix():
    from native_runner.training.replay252k import batch_actor, model, reinforcement

    torch.manual_seed(123)
    policy = model.Policy().cuda().eval()
    lane = batch_actor.LanePolicy(4, policy, reinforcement.Heads().cuda())
    events = torch.zeros((4, 288, 6), device="cuda", dtype=torch.long)
    events[:, :, 0].random_(2, 124)
    events[:, :, 1].random_(1, 3)
    events[:, :, 5] = torch.arange(288, device="cuda")
    for i in range(0, 288, 2):
        hidden = batch_actor.incremental(policy, events[:, i:i+2], torch.full((4,), i, device="cuda"),
                                         lane.storage, lane.ticks)
        if i in (0, 30, 32, 126, 286):
            for size in (1, 2):
                length = torch.full((4,), i + size, device="cuda")
                expected = reinforcement.ops().policy(events[:, :i+size], length, lane.weights)[1]
                torch.testing.assert_close(hidden[:, size-1], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.no_grad()
def test_partner_stream_preserves_draws():
    from native_runner.training.replay252k import batch_actor, model, reinforcement

    class Serial(batch_actor.BatchActor):
        def _forward(self):
            return torch.cat([p.forward(x) for p, x in zip(self.policies, self.device.chunk(2), strict=True)])

    with torch.random.fork_rng():
        torch.manual_seed(42)
        players = [(model.Policy().cuda().eval(), reinforcement.Heads().cuda()) for _ in range(2)]
        outputs = []
        for cls in (Serial, batch_actor.BatchActor):
            actor = cls(32, players)
            torch.cuda.manual_seed(241)
            actor.start()
            inputs = np.zeros(tuple(actor.device.shape), np.int32)
            field = SimpleNamespace(inputs=actor.device)
            inputs[:, 1:4] = [1, 60000, 1]
            inputs[:, 4:8] = [7, 24, 39, 100]
            inputs[:, batch_actor.HEADER:] = 0x01010101
            records = []
            for i in range(40):
                inputs[:, 0] = i + 1
                inputs[:, 8] = i + 2
                actor.device.copy_(torch.from_numpy(inputs))
                records.append(actor.sample(field).copy())
            outputs.append((np.stack(records), torch.cuda.get_rng_state()))
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        assert torch.equal(outputs[0][1], outputs[1][1])


def test_delta_frames(tmp_path):
    import os
    from pathlib import Path
    import shlex
    import subprocess

    test = Path(__file__).with_name("replay252k_delta.cpp")
    binary = tmp_path / "delta_test"
    subprocess.run([*shlex.split(os.getenv("CXX", "c++")), "-std=c++17", str(test), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_learning_digest_checks_adam_and_weights():
    from native_runner.training.replay252k.arena_runtime import state_digest

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones((1, 2))).sum().backward()
    opt.step()
    baseline = state_digest(model, opt)
    assert baseline == state_digest(model, opt)
    opt.state[model.weight]["exp_avg"].zero_()
    assert baseline != state_digest(model, opt)
    second = state_digest(model, opt)
    with torch.no_grad():
        model.bias.add_(1)
    assert second != state_digest(model, opt)


def test_training_capacity_and_legacy_quota(monkeypatch):
    monkeypatch.setattr(batch_games, "collector", lambda: None)
    caps = dict(batch_v=1, wait_windows=1)
    env = SimpleNamespace(native=SimpleNamespace(confirm_identity=lambda: caps))
    for capacity in (None, 32, 500, 1023):
        caps["batch_capacity"] = capacity
        with pytest.raises(ValueError, match="1024"):
            round_games.preflight(env)
    caps["batch_capacity"] = 1024
    round_games.preflight(env)
    caps["wait_windows"] = 8
    with pytest.raises(ValueError, match="1024"):
        round_games.preflight(env)
    for config, quota in [(round_games.PARALLEL, 1024), (round_games.FIVE_TICK_PARALLEL, 1024), (round_games.LEGACY_PARALLEL, 500)]:
        recipe = dict(parallel_arena=config, arena_games=quota)
        assert volume.arena_target(recipe, 109) == quota
        with pytest.raises(ValueError):
            volume.arena_target(dict(recipe, arena_games=1524-quota), 109)
    assert volume.EVAL_GAMES == 2048


def test_full_batch_gradient_matches_uneven_blocks():
    from native_runner.training.replay252k import reinforcement as rl

    def fit(blocks, drift=False):
        model = torch.nn.Linear(1, 1, bias=False).double()
        heads = torch.nn.Linear(1, 1, bias=False).double()
        with torch.no_grad():
            model.weight.fill_(-1.)
            heads.weight.zero_()
        x = torch.arange(1, 8, dtype=torch.float64)[:, None] / 7
        old = model(x).flatten().detach()
        values = heads(x).flatten().detach()
        optimizer = torch.optim.SGD([*model.parameters(), *heads.parameters()], lr=.001)
        passes = 0

        def batches(training):
            nonlocal passes
            passes += int(training)
            for idx in blocks:
                logp = model(x[idx]).flatten()
                if drift and passes == 2 and idx == blocks[-1]:
                    logp = logp - 1
                yield idx, logp, heads(x[idx]).flatten()

        result = rl.optimize(model, heads, optimizer, old, values, x.flatten(),
                             torch.ones_like(old, dtype=torch.bool), batches, accumulate=True)
        return torch.cat([model.weight, heads.weight]), result

    blocks = [slice(0, 2), slice(2, 7)]
    actual, report = fit(blocks)
    expected, _ = fit([slice(None)])
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert report["steps"] == 2 and report["quality"]["scored"] == 14
    partial, stopped = fit(blocks, drift=True)
    single, _ = fit([slice(None)], drift=True)
    torch.testing.assert_close(partial, single, rtol=1e-12, atol=1e-12)
    assert stopped["early_stop"] and stopped["steps"] == 1 and stopped["quality"]["scored"] == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.no_grad()
def test_indexed_attention_keeps_other_lanes():
    from native_runner.training.replay252k.batch_attention import attend

    torch.manual_seed(83)
    original = torch.randn(2, 11, 3, 289, 64, device="cuda")
    qkv = torch.randn(11, 2, 576, device="cuda")
    start = torch.arange(11, device="cuda") * 28
    start[10] = 287
    selected = torch.tensor([10, 7, 0, 4, 3], device="cuda")
    full, compact = original.clone(), original.clone()
    expected = attend(qkv, full, start)
    actual = attend(qkv[selected], compact, start[selected], selected)
    assert torch.equal(actual, expected[selected])
    original[:, selected] = full[:, selected]
    assert torch.equal(original, compact)


def test_merged_ppo_preserves_small_group_stop():
    from native_runner.training.replay252k import reinforcement as rl

    def fit(merge, drift):
        model = torch.nn.Linear(1, 1, bias=False).double()
        heads = torch.nn.Linear(1, 1, bias=False).double()
        with torch.no_grad():
            model.weight.fill_(-1.)
            heads.weight.zero_()
        x = torch.arange(1, 33, dtype=torch.float64)[:, None] / 32
        old = model(x).flatten().detach()
        values = heads(x).flatten().detach()
        optimizer = torch.optim.SGD([*model.parameters(), *heads.parameters()], lr=.001)
        passes = 0

        def batches(training):
            nonlocal passes
            passes += int(training)
            sizes = [12, 6, 13, 1]
            idx = torch.arange(len(x))
            for part in ([idx] if merge and training else idx.split(sizes)):
                scores = model(x[part]).flatten()
                if drift and passes == 2:
                    # 只让末组越限。按整批取平均会错误放行。
                    scores = scores - (part == 31) * .4
                extra = (sizes,) if merge and training else ()
                yield part, scores, heads(x[part]).flatten(), *extra

        result = rl.optimize(model, heads, optimizer, old, values, x.flatten(),
                             torch.ones_like(old, dtype=torch.bool), batches, accumulate=True)
        return torch.cat([model.weight, heads.weight]), result

    for drift in (False, True):
        ref, baseline = fit(False, drift)
        actual, report = fit(True, drift)
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
        assert report["early_stop"] == baseline["early_stop"] == drift
        assert report["steps"] == baseline["steps"] == (1 if drift else 2)
        assert report["quality"]["scored"] == 32 * report["steps"]
        assert report["kl"] == pytest.approx(baseline["kl"])


def test_history_graph_routing_and_reset():
    from native_runner.training.replay252k import batch_actor

    # 不建局，用完整宽度索引核对双侧调度。实际 CUDA 键值写回由独立测试覆盖。
    actor = object.__new__(batch_actor.BatchActor)
    headers = np.zeros((2048, 2), np.int32)
    actor.last_header = np.zeros_like(headers)
    actor.index_array = np.zeros((2, batch_actor.HISTORY_ROWS), dtype=np.int64)
    actor.policies = [SimpleNamespace(storage=torch.zeros(1), hidden=torch.zeros(1), public=None,
                                     ages=torch.ones(1), seen=torch.ones(1), cells=torch.ones(1)) for _ in range(2)]
    events = []
    actor.graph = SimpleNamespace(replay=lambda: events.append("全量"))
    actor.partial = SimpleNamespace(replay=lambda: events.append("增量"))
    actor.picks = None
    actor.device = torch.zeros(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(synchronize=lambda: None))
        actor.start()
        headers[:] = [1, 1]
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
        headers[[800, 2024]] = [3, 2]
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
        for indices, required in zip(actor.index_array, (800, 1000), strict=True):
            assert len(set(indices)) == len(indices) and required in indices
        headers[[800, 2024], 1] = 1
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
        assert 800 in actor.index_array[0] and 1000 in actor.index_array[1]
        headers[:513, 0] += 1
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
        actor.start()
        actor.sample(SimpleNamespace(inputs=actor.device, headers=headers))
    assert events == ["全量", "增量", "增量", "全量", "全量"]


def test_native_tick_coverage_and_legacy_audit():
    assert round_games.PARALLEL["decision_ticks"] == round_games.PARALLEL["windows"] == 1
    game = dict(ticks=6144, frames=6015, decision_ticks=1)
    round_games.verify_cadence(game, round_games.PARALLEL)
    for invalid in (dict(game, frames=6014), dict(game, frames=6016), dict(game, decision_ticks=5)):
        with pytest.raises(ValueError):
            round_games.verify_cadence(invalid, round_games.PARALLEL)
    for config in (round_games.LEGACY_PARALLEL, round_games.FIVE_TICK_PARALLEL):
        round_games.verify_cadence(dict(decision_ticks=5), config)
        with pytest.raises(ValueError):
            round_games.verify_cadence(game, config)


@pytest.mark.parametrize("with_board", [False, True])
def test_every_tick_ppo_compact_waits_match_dense(with_board):
    from native_runner.training.replay252k import neural, reinforcement as rl, tactics
    from native_runner.training.replay252k.model import Policy

    torch.manual_seed(817)
    policy, heads = Policy(placement_memory=True), rl.Heads()
    if with_board:
        heads.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True)
    aux = heads if with_board else dict(heads.named_parameters())
    histories = np.zeros((2, 2, 6), np.int32)
    histories[:, 1] = [3, 2, 20, 6, 1, 1]
    info = np.zeros((6, 9 + tactics.BOARD), np.int32)
    info[:, 0] = [0, 0, 0, 1, 1, 1]
    info[:, 1] = [0, 0, 1, 0, 0, 0]
    info[:, 2:7] = [50000, 2, 3, 4, 5]
    info[:, 7] = [0, 3, 0, 0, 0, 3]
    info[:, 8] = [0, 19, 0, 0, 0, 19]
    info[:, 9] = [130, 131, 132] * 2
    info[:, 11:15] = [2, 3, 4, 5]
    info[:, 15:27] = 4000
    memory = np.zeros((3, 248), np.int32)
    memory[1, 3] = 1
    memory[1, 127] = 20
    lookup = np.array([[0, -1], [0, 0], [1, -1], [2, -1], [2, -1], [2, 1]], np.int32)
    stats = np.zeros((6, 5))
    masks = np.zeros((6, 576), np.uint8)
    masks[1, 10:30] = 1
    masks[5, 15:45] = 1

    arrays = histories, info, np.array([0, 3, 6]), stats, masks[[1, 5]]

    def score(reference):
        batch = batch_games.TrainingBatch(policy, arrays)
        if reference:
            # 与手工逐决策轮转表独立对照。
            dense = torch.zeros((2, 2, 248), dtype=torch.int32)
            dense[batch.lanes.long(), batch.positions] = torch.tensor(memory[lookup[:, 0]])
            batch.ages, batch.previous = dense.split(124, -1)
        logp, value = batch.score(aux, *next(batch.groups(None, 2)))
        gradient = torch.autograd.grad((logp + value).sum(), (policy.emb[0].weight, heads.gate.weight))
        return logp, value, gradient

    torch.testing.assert_close(score(False), score(True), atol=0., rtol=0.)
    with pytest.raises(ValueError, match="落点索引"):
        batch_games.TrainingBatch(policy, (*arrays[:-1], arrays[-1][:1]))
