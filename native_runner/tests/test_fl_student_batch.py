"""端上逐局与训练批次使用同一批观测、历史、合法牌及技能状态。"""

import greenlet
import numpy as np
import pytest
import torch

from fl_royale import student_batch as batch
from fl_royale.on_device.python.replay_policy import Hog26Policy
from fl_royale.reward_host import ops as host_ops
from fl_royale.training import tracking_rules
from native_runner.training.replay252k import model, neural, reinforcement, skills


def parameters(expanded=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        policy = model.Policy(placement_memory=True, rotation_context=True, confidence=True)
        heads = reinforcement.Heads()
        heads.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True)
        heads.forms = skills.Forms(expanded=expanded)
        with torch.no_grad():
            for p in heads.parameters():
                if not torch.count_nonzero(p):
                    p.normal_(std=0.1)
    weights = dict(ids=np.arange(122), **{k: v.numpy() for m in (policy, heads) for k, v in m.state_dict().items()})
    return policy, heads, weights


def deployed(weights):
    policy = Hog26Policy(weights)
    policy.enable_opponent_tracking(*tracking_rules())
    policy.opponent.update(0, (), 4)
    return policy


def reference(policy, board, extra, cards, mana):
    joint, context, parts = policy.joint_scores(board, extra, cards, mana)
    grids = [policy.joint_grid(parts, context, c, i).ravel() for i, c in enumerate(board[2:6])]
    return np.concatenate((joint, context, *grids))


def packet(policy, board, extra, mana, cards, events=None):
    return host_ops().student_packet(
        int(board[0]),
        [] if events is None else events,
        (
            board,
            extra,
            mana,
            policy.public_events,
            policy.age[2],
            cards,
            batch.public_state(policy.opponent, int(board[0])),
        ),
    )


def test_native_student_packet_preserves_fields_and_event_order():
    _, _, weights = parameters()
    mobile = deployed(weights)
    mobile.append(2, 2, 17, 130)
    board = np.arange(batch.BOARD, dtype=np.int32)
    extra = np.arange(batch.EXTRA, dtype=np.int32)
    events = [(2, 2, 17, 130, 0, 0), (3, 1, 20, 130, 1, 1)]
    actual = packet(mobile, board, extra, 73454, [2, 3], events)
    expected = np.zeros(batch.INPUT, np.float32)
    expected[:3] = [0, len(events), 1]
    expected[3:15] = np.ravel(events)
    state = batch.public_state(mobile.opponent, 0)
    expected[-sum(batch.FIELDS) :] = np.concatenate(
        (board, extra, [73454], np.asarray(mobile.public_events).T.ravel(), mobile.age[2], [2, 3, 0, 0], state)
    )
    np.testing.assert_array_equal(actual, expected)
    expected[-sum(batch.FIELDS) :] = 0
    expected[2] = 0
    np.testing.assert_array_equal(host_ops().student_packet(0, events), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_cuda_score_pack_preserves_values_and_invalid_flags():
    joint = torch.zeros((6, batch.CARDS), device="cuda")
    scene = torch.zeros((6, 64), device="cuda")
    grid = torch.arange(6 * 4 * 576, dtype=torch.float32, device="cuda").view(6, -1)
    joint[0, -1] = -torch.inf
    joint[1, 0] = torch.inf
    joint[2, 9] = torch.nan
    scene[3, 1] = -torch.inf
    grid[4, -1] = torch.nan
    grid[5, -1] = torch.inf
    packed = batch._checked_scores(joint, scene, grid)
    torch.testing.assert_close(packed[:, :-1], torch.cat((joint, scene, grid), 1), rtol=0, atol=0, equal_nan=True)
    assert packed[:, -1].tolist() == [0, 1, 1, 1, 1, 1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("expanded", [False, True])
def test_same_batch(monkeypatch, device, expanded):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("无显卡")
    policy, heads, weights = parameters(expanded)
    monkeypatch.setattr(reinforcement, "restore", lambda _: heads)
    runner = batch.StudentBatch({"weights": policy.state_dict()}, weights["ids"], device)
    mobile = deployed(weights)
    rows, hidden, expected = [], [], []
    for i, cards in enumerate(([2, 3, 4, 5], [], [2, 4], [3, 5], [2], [])):
        if i:
            mobile.append(2, 2, 17, 130 + i)
            mobile.append(5, 1, 0, 130 + i)
        board = np.array([130 + i, 130 + i - mobile.tick, 2, 3, 4, 5] + [4000] * 12 + [0] * 64, np.int32)
        board[9] -= 500 * i
        board[20] = 3 * i
        extra = np.zeros(112, np.int32)
        extra[:7] = [1, 2, 1, 0, 2, 3, 4]
        extra[15] = int(i in (1, 2))
        mobile.opponent.update(130 + i, [(i, False)] if i else [], 4)
        expected.append(reference(mobile, board, extra, cards, 70000))
        rows.append(packet(mobile, board, extra, 70000, cards)[-sum(batch.FIELDS) :])
        hidden.append(mobile.h.copy())
    expected = np.stack(expected)
    actual = (
        runner.scores(torch.as_tensor(np.stack(rows), device=device), torch.as_tensor(np.stack(hidden), device=device))
        .cpu()
        .numpy()
    )
    assert actual.shape == (6, batch.OUTPUT)
    actual = np.stack(
        [
            batch._four_slots(mobile, answer, row[:82].astype(np.int32), row[82:194].astype(np.int32))
            for row, answer in zip(rows, actual, strict=True)
        ]
    )
    assert batch.compare(expected, actual)["rows"] == 6
    actual[1, 2] = 0
    with pytest.raises(ValueError):
        batch.compare(expected, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 图需要显卡")
@pytest.mark.parametrize("wide", [False, True])
def test_incremental_graph_preserves_world_and_order(monkeypatch, wide):
    policy, heads, weights = parameters(wide)
    monkeypatch.setattr(reinforcement, "restore", lambda _: heads)
    runner = batch.StudentInference({"weights": policy.state_dict()}, weights["ids"], 128)
    mobile = deployed(weights)
    students = {i: batch.BatchedPolicy(weights, check_history=True) for i in (0, 3, 98)}
    for i, order in enumerate(([0, 3, 98], [98, 0, 3], [3, 0], [0], [0])):
        tick = 130 + 5 * i
        packets, expected = [], []
        for world in order:
            student = students[world]
            if tick == 130:
                student.opponent.update(0, (), 4)
            student.opponent.update(tick, [(world, False)] if tick == 135 else [], 4)
            if tick == 135:
                for n in range(world % 4 + 1):
                    student.append(2 + n, n % 2 + 1, 1 + world, tick)
            elif tick == 140:
                student.append(2, 2, 15, tick)
            board = np.array([tick, tick - student.tick, 2, 3, 4, 5] + [4000] * 12 + [0] * 64, np.int32)
            extra = np.zeros(112, np.int32)
            active = (tick != 135 or world != 0) and tick != 145
            if active:
                inputs = packet(student, board, extra, 77000, [2, 3, 4, 5], student.events)
                mobile.h = student.h
                mobile.age[:] = student.age
                mobile.last_cell[:] = student.last_cell
                mobile.public_events = student.public_events
                mobile.opponent = student.opponent
                expected.append(reference(mobile, board, extra, [2, 3, 4, 5], 77000))
            else:
                inputs = host_ops().student_packet(tick, student.events)
            student.events.clear()
            packets.append(inputs)
        actual = runner.forward(order, np.stack(packets))
        if expected:
            expanded = [batch._four_slots(mobile, answer, board, extra) for answer in actual]
            batch.compare(np.stack(expected), np.stack(expanded))
        else:
            assert actual.shape == (0, batch.OUTPUT)
    with pytest.raises(ValueError, match="拍号"):
        runner.forward([0], np.stack(packets))


def test_student_shared_results():
    from types import SimpleNamespace

    from native_runner.training.v4 import parallel_fl16 as scheduler

    called = []
    workers = {
        1: (SimpleNamespace(send=called.append), [1], None),
        3: (SimpleNamespace(send=called.append), [0, 2], None),
        5: (SimpleNamespace(send=called.append), [0, 3], None),
    }
    buffers = {k: bytearray(4 * max(batch.INPUT, batch.OUTPUT) * len(v[1])) for k, v in workers.items()}
    for k, flags in ((1, [0]), (3, [0, 1]), (5, [1, 1])):
        np.ndarray((len(flags), batch.INPUT), np.float32, buffer=buffers[k])[:, 2] = flags

    def forward(ids, packets):
        assert ids == [33, 96, 98, 160, 163] and packets.shape == (5, batch.INPUT)
        active = np.array(ids)[packets[:, 2].astype(bool)]
        return np.broadcast_to(active[:, None], (len(active), batch.OUTPUT))

    assert scheduler._infer_student(SimpleNamespace(forward=forward), workers, buffers, scheduler.REWARD_TRAINING) == (
        5,
        3,
    )
    assert called == [0, 1, 2]
    assert np.frombuffer(buffers[3], np.float32)[0] == 98
    assert np.frombuffer(buffers[5], np.float32).reshape(2, -1)[:, 0].tolist() == [160, 163]


def test_worker_resumes_wait_and_scored_worlds(monkeypatch):
    from types import SimpleNamespace

    from native_runner.training.v4 import parallel_fl16 as scheduler

    memory = bytearray(4 * max(batch.INPUT, batch.OUTPUT) * 2)
    monkeypatch.setattr(scheduler, "environment", lambda *_: SimpleNamespace())
    monkeypatch.setattr(scheduler.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(scheduler.gc, "freeze", lambda: None)
    monkeypatch.setattr(scheduler.gc, "set_threshold", lambda *_: None)
    seen = {}

    def job(slot, _):
        if slot in (2, 5):
            packet = np.zeros(batch.INPUT, np.float32)
            packet[2] = slot == 5
            seen[slot] = greenlet.getcurrent().parent.switch(packet)

    class Connection:
        def send(self, value):
            if isinstance(value, str):
                pytest.fail(value)
            sent.append(value)

        def recv(self):
            packets = np.ndarray((2, batch.INPUT), np.float32, buffer=memory)
            np.testing.assert_array_equal(packets[:, 2], [0, 1])
            np.ndarray((batch.OUTPUT,), np.float32, buffer=memory).fill(5)
            return 1

        def close(self):
            pass

    sent = []
    scheduler._worker(Connection(), memory, 0, job, None, {}, scheduler.REWARD_TRAINING, b"")
    assert sent == [({}, 2, ([2, 5], None)), ({}, 0, None)] and seen[2] is None
    assert (seen[5] == 5).all()


def test_boundary_uses_same_noise_once():
    student = object.__new__(batch.BatchedPolicy)
    student.boundary_checks = student.boundary_changes = 0
    student.rng = np.random.default_rng(102)
    rng = np.random.default_rng(102)
    raw = -rng.gumbel(size=3)
    precise = raw + np.array([0.0, 1.0e-5, 0.0])
    assert student._choice(raw, lambda: precise) == 1
    assert student.boundary_checks == student.boundary_changes == 1
    assert student.rng.bit_generator.state == rng.bit_generator.state


def test_cpu_recheck_replays_only_pending_history():
    _, _, weights = parameters()
    solo = Hog26Policy(weights)
    student = batch.BatchedPolicy(weights)
    student.checked.append({"tick": 130})
    for tick in (135, 165, 178):
        for p in (solo, student):
            p.append(2, 1, 0, tick)
            p.append(4, 2, 102, tick)
        board = np.array([tick, 0, 2, 3, 4, 5] + [4000] * 12 + [0] * 64, np.int32)
        extra = np.zeros(112, np.int32)
        student.current = board, extra, [3, 5], 75000
        student.cpu_result = None
        actual = student._cpu_scores()
        expected = solo.joint_scores(*student.current)
        np.testing.assert_array_equal(student.h, solo.h)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        assert not student.cpu_events and student._cpu_scores() is actual


def test_critical_sample_gradient_uses_deciding_distribution():
    _, _, weights = parameters()
    student = batch.BatchedPolicy(weights)
    student.rng = np.random.default_rng(45)
    noise = np.random.default_rng(45).gumbel(size=124)
    raw = np.full(124, -np.inf, dtype=np.float32)
    raw[[0, 2]] = -noise[[0, 2]]
    precise = raw.copy()
    precise[2] += 1e-5
    context = np.ones(64, np.float32)
    student.cpu_result = precise, context, None
    student.last_frame = 130
    assert student.sample_joint(raw, np.zeros_like(context)) == 2
    assert student.decisions == 1
    result = student.trace.reduce(np.ones((1, 2)))
    np.testing.assert_allclose(result[0, 0], np.full(65, 1 / (1 + np.exp(precise[2] - precise[0]))), atol=1e-7)
    assert not np.any(result[:, 1:])


@pytest.mark.parametrize("owner", [0, 1])
def test_native_choice_only_scores_selected_slot(monkeypatch, owner):
    """用同一随机流核对端上选牌与落点，并检查等待时跳过落点计算。"""
    from types import SimpleNamespace as NS

    from fl_royale.hog26_deck import DECK
    from native_runner.contracts import ActionKind

    policy, heads, weights = parameters()
    with torch.no_grad():
        heads.forms.decision.bias[0] = 100.0
    weights["ids"][:8] = DECK
    monkeypatch.setattr(reinforcement, "restore", lambda _: heads)
    runner = batch.StudentBatch({"weights": policy.state_dict()}, weights["ids"], "cpu")
    mobile, student = deployed(weights), batch.BatchedPolicy(weights)
    extra = np.zeros(112, np.int32)
    extra[:7] = [1, 2, 1, 0, 2, 3, 4]
    board = np.array([130, 130, 2, 3, 4, 5] + [4000] * 12 + [0] * 64, np.int32)
    for p in (mobile, student):
        p.last_frame, p.frame_ticks, p.extra, p.source = 130, 5, extra, None
        p.rng = np.random.default_rng(581)
    legal = np.zeros((32, 18), bool)
    legal[3, 1] = legal[7, 15] = True
    masks = {
        str(i): {
            "visible_card_id": card,
            "effective_card_id": card,
            "form_code": int(extra[i]),
            "effective_cost": 3,
            "row_major": legal,
        }
        for i, card in enumerate(DECK[:4])
    }
    obs = NS(tick=130, owner=owner, action_mask=NS(hand_slots=(True,) * 4, placement_masks=masks))
    evaluated = []
    original = batch._placement

    def count(*args):
        evaluated.append(args[3])
        return original(*args)

    monkeypatch.setattr(batch, "_placement", count)

    def act():
        for p in (mobile, student):
            if p.opponent.tick is None:
                p.opponent.update(0, (), 4)
            p.opponent.update(obs.tick, (), 4)
        job = greenlet.greenlet(student.native_action)
        request = job.switch(obs, board, 70000, training=True)
        features = torch.from_numpy(request[None, -sum(batch.FIELDS) :])
        answer = runner.scores(features, torch.from_numpy(student.h[None])).numpy()[0]
        result = job.switch(answer)
        assert job.dead
        assert result == mobile.native_action(obs, board, 70000, training=True)
        assert mobile.rng.bit_generator.state == student.rng.bit_generator.state
        return result

    action = act()
    assert action.kind == ActionKind.PLAY_CARD
    assert len(evaluated) == 5 and evaluated[-1] == board[2 + action.hand_slot]
    assert len(student.placements) == 1 and len(student.checked) == 1
    tick, cell, gradient, _ = student.placements[0]
    x, y = action.target_grid
    assert tick == 130 and cell == (x + 18 * y if owner else 575 - x - 18 * y)
    assert np.all(gradient[~(legal if owner else legal[::-1, ::-1]).ravel()] == 0.0)
    evaluated.clear()
    with torch.no_grad():
        heads.forms.decision.bias[0] = -100.0
    obs.tick = student.last_frame = mobile.last_frame = 131
    board[:2] = 131
    assert act().kind == ActionKind.WAIT
    assert not evaluated and len(student.placements) == 1 and student.decisions == 2


def test_critical_grid_uses_cpu_hidden_and_mask_without_resampling(monkeypatch):
    _, _, weights = parameters()
    student = batch.BatchedPolicy(weights)
    student.rng = np.random.default_rng(993)
    rng = np.random.default_rng(993)
    noise = rng.gumbel(size=576)
    scores = np.full(576, -np.inf, np.float32)
    scores[[14, 24]] = -noise[[14, 24]]
    precise = np.full(576, 100.0, np.float32)
    precise[[14, 24]] = scores[[14, 24]] + [0.0, 0.0003]
    hidden = np.arange(96, dtype=np.float32)
    student.selected = 2, 0
    student.last_frame = 140
    student.cell_hidden = np.zeros_like(hidden)
    student.cpu_result = None, np.ones(64), (np.ones(64), np.ones((4, 12)))
    monkeypatch.setattr(batch, "_placement", lambda *_: (precise.reshape(32, 18), hidden))
    assert student.draw(scores) == 24
    assert student.boundary_checks == 1 and student.rng.bit_generator.state == rng.bit_generator.state
    tick, cell, gradient, captured = student.placements[0]
    assert (tick, cell) == (140, 24) and np.count_nonzero(gradient) == 2
    assert gradient[24] == pytest.approx(1.0 / (1 + np.exp(float(precise[24]) - precise[14])))
    np.testing.assert_array_equal(captured, hidden)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_public_belief_matches_mobile_across_rate_changes_and_unknowns(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("无显卡")
    from fl_royale.hog26_deck import DECK

    _, _, weights = parameters()
    weights["ids"][:8] = DECK
    tracker = deployed(weights).opponent
    condition = batch.PublicBelief(weights["ids"], device)
    rng = np.random.default_rng(73)
    inputs, ticks, states, expected = [], [], [], []
    observations = [
        (130, [], 4),
        (135, [(DECK[3], False)], 4),
        (140, [(DECK[1], True), (DECK[4], False)], 4),
        (2399, [(DECK[2], False)], 4),
        (2401, [(DECK[5], False)], 4),
        (4790, [(DECK[6], False)], 4),
        (4800, [(DECK[7], False)], 4),
        (4801, [(DECK[0], False)], 4),
        (4802, [], None),
        (5999, [(DECK[4], False)], 4),
    ]
    for tick, plays, size in observations:
        tracker.update(tick, plays, size)
        prior = rng.random((7, 124), dtype=np.float32)
        prior /= prior.sum(1, keepdims=True)
        inputs.append(prior)
        ticks.append([tick])
        states.append(batch.public_state(tracker, tick))
        expected.append(tracker.condition(prior))
    assert states[-3][1] == 0 and states[-2][1] == -1
    with pytest.raises(ValueError, match="同步"):
        batch.public_state(tracker, tick - 1)
    result = condition(*(torch.as_tensor(np.stack(x), device=device) for x in (inputs, ticks, states)))
    np.testing.assert_allclose(result.cpu().numpy(), expected, atol=3e-7, rtol=1e-6)
    np.testing.assert_allclose(result.sum(2).cpu().numpy(), 1, atol=3e-7)


def test_compact_packet_rejects_duplicate_or_invalid_slots():
    _, _, weights = parameters()
    mobile = deployed(weights)
    board = np.zeros(batch.BOARD, np.int32)
    extra = np.zeros(batch.EXTRA, np.int32)
    for legal in ([1], [124], [3, 3], [2, 3, 4, 5, 6]):
        with pytest.raises(ValueError, match="合法牌"):
            packet(mobile, board, extra, 60000, legal)
