"""满批老师采集的协议、记忆隔离及跨进程张量检查。"""
import mmap
from io import BytesIO
from types import SimpleNamespace

import greenlet
import numpy as np
import pytest
import torch

from native_runner.training.v4 import parallel_fl16 as batch


def test_tower_cache_keeps_tick_damage_and_activation_separate():
    from native_runner.battle_env import _ordinary_tower_provenance
    from native_runner.contracts import ContractError, TowerStateV1

    fields = {"entity_id": 0, "owner": 0, "tower_kind": "king", "position": (9000., 3000.),
                  "hitpoints": 1000., "max_hitpoints": 1000., "tower_troop_id": None, "active": True,
                  "status": (), "runtime_provenance": _ordinary_tower_provenance(130)}
    original = batch._tower_state(**fields)
    assert original == TowerStateV1(**fields)
    assert batch._tower_state(**fields) is original
    for change in ({"hitpoints": 990.}, {"status": ("activated",)}, {"max_hitpoints": 1100.},
                   {"runtime_provenance": _ordinary_tower_provenance(131)}):
        changed = fields | change
        result = batch._tower_state(**changed)
        assert result == TowerStateV1(**changed) and result != original
    with pytest.raises(ContractError):
        batch._tower_state(**(fields | {"hitpoints": 1001.}))


def test_open_requires_independent_worlds():
    commands = ['configure {}'] * batch.WIDTH
    with pytest.raises(ValueError):
        batch.exchange(None, commands[:-1], True)
    with pytest.raises(ValueError):
        batch.exchange(None, [*commands[:-1], ''], True)

    def repeated(wire):
        assert wire.startswith('group 5 {}\t {}')
        assert wire.count('\t') == 1023
        return b'{"generation":1}\n' * batch.WIDTH

    with pytest.raises(RuntimeError, match='代号重复'):
        batch.exchange(SimpleNamespace(batch_request=repeated), commands, True)


def _shared_bridge(reply):
    def into(wire, frames):
        payload = reply(wire)
        frames[:len(payload)] = payload
        return len(payload)

    return SimpleNamespace(batch_request_into=into)


def test_skip_finished_slots():
    commands = [''] * batch.WIDTH
    commands[1] = 'step 2 130 5'
    commands[-1] = 'status 1024 4310'

    def reply(wire):
        assert wire.removeprefix('roll v4 ').split('\t') == commands
        return b'first\nlast\n'

    frames = bytearray(64)
    offsets = batch.exchange(_shared_bridge(reply), commands, False, frames=frames)
    assert [bytes(frames[a:b]) for a, b in offsets] == [b'first', b'last']
    with pytest.raises(RuntimeError, match='回复缺失'):
        batch.exchange(_shared_bridge(lambda _: b'first\n'), commands, False, frames=frames)
    with pytest.raises(ValueError, match="共享帧"):
        batch.exchange(None, commands, False)
    with pytest.raises(ValueError, match="batch_request_into"):
        batch.World({}).batch_request("roll v4 status")


@pytest.mark.parametrize("payload", [b"one\n", b"one\ntwo", b"\ntwo\n", b"one\ntwo\nthree\n"])
def test_shared_frames_reject_incomplete_or_extra_lines(payload):
    with pytest.raises(RuntimeError, match="回复缺失"):
        batch._frame_offsets(payload + b"stale\n", len(payload), 2)


def test_shared_frames_keep_sparse_order_and_ignore_previous_tail(monkeypatch):
    from native_runner.training.v4 import offline_backend_fl16 as fl

    class ShortReads(BytesIO):
        def readinto(self, target):
            return super().readinto(target[:7])

    monkeypatch.setattr(fl, "MAX_BATCH_BYTES", 256)
    native = batch.World({"batch_v": 1})
    commands = [""] * batch.WIDTH
    commands[3], commands[-1] = "step 4 130 1", "status 1024 4912"
    payload = b'{"ok":true,"generation":4}\n{"ok":true,"generation":1024}\n'
    native._reader = ShortReads(payload)

    def header(wire):
        assert wire == "roll v4 " + "\t".join(commands)
        return {"batch_v": 1, "bytes": len(payload), "engine_ns": 12}

    monkeypatch.setattr(native, "_request", header)
    with mmap.mmap(-1, 256) as frames:
        frames[:len(payload) + 4] = b"x" * len(payload) + b"old\n"
        offsets = list(batch.exchange(native, commands, False, frames=frames))
        with memoryview(frames).toreadonly() as view:
            worker = batch.World({}, view)
            for command, offset, expected in zip((commands[3], commands[-1]), offsets, (4, 1024), strict=True):
                task = greenlet.greenlet(worker._request)
                assert task.switch(command) == command
                assert task.switch(offset)["generation"] == expected
        assert native.batch_engine_ns == 12
        native._reader = ShortReads(payload[:-1])
        with pytest.raises(fl.RunnerError, match="响应不完整"):
            batch.exchange(native, commands, False, frames=frames)
        assert native._reader is None


def test_teacher_action_slice_round_trip():
    from dataclasses import fields, replace
    from multiprocessing import Pipe

    from native_runner.training.v4.tensors import ActionSequenceV4

    gate = torch.arange(6) % 2
    slots = torch.arange(12).reshape(2, 6).T
    sequence = ActionSequenceV4(gate, gate * 2, slots - 1, slots + 2**45, slots + 20, slots % 3)
    packed = batch._pack_actions(sequence).numpy()
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        writer.send_bytes(memoryview(packed[2:5]).cast("B"))
        result = batch._receive_actions(reader, 3)
        for field in fields(sequence):
            assert torch.equal(getattr(result, field.name), getattr(sequence, field.name)[2:5])
        writer.send_bytes(b"short")
        with pytest.raises(RuntimeError, match="回包长度"):
            batch._receive_actions(reader, 3)
    with pytest.raises(ValueError):
        batch._pack_actions(replace(sequence, gate=gate.int()))
    with pytest.raises(ValueError):
        batch._pack_actions(replace(sequence, target_cell=slots[:, :1]))


@torch.inference_mode()
def test_frozen_relation_indices_preserve_sparse_and_duplicate_edges():
    from native_runner.tests.test_training_v4_model import _model
    from native_runner.training.v4.components import _relation_indices
    from native_runner.training.v4.tensors import RelationEdgesV4

    block = _model().eval().relation_transformer.blocks[0]
    source = torch.tensor([[0, 3], [0, 1], [2, 3], [0, 0]]).T
    target = torch.tensor([[2, 2, 1, 2], [1, 3, 1, 0]])
    kinds = torch.tensor([[0, 1, 1, 0], [1, 0, 1, 0]])
    mask = torch.tensor([[True, True, False, True], [True, False, True, False]])
    for valid in (mask, torch.zeros_like(mask), mask[:, :0]):
        n = valid.shape[1]
        edges = RelationEdgesV4(source[:, :n], target[:, :n], kinds[:, :n], valid)
        expected = block._sparse_bias(edges, token_count=5, dtype=torch.float32)
        actual = block._sparse_bias(edges, token_count=5, dtype=torch.float32, indices=_relation_indices(edges, 5))
        assert torch.equal(expected, actual)


def _shared_part(part):
    shared = bytearray(1024 * 1024)
    size = batch._write_teacher(part, shared)
    return np.frombuffer(shared, np.uint8, count=size), part.batch_size


def test_reject_mismatched_teacher_fragments():
    from native_runner.tests.test_training_v4_model import _batch

    part = _batch(2)
    data, count = _shared_part(part)
    stage = batch._TeacherInput("cpu")
    for block in ((data, count - 1), (data[:-1], count), (np.pad(data, (0, 64)), count)):
        with pytest.raises(ValueError):
            stage.pack([block])
    with pytest.raises(ValueError, match="容量"):
        batch._write_teacher(part, bytearray(1))


@pytest.mark.parametrize("count", [256, 512])
def test_spatial_empty_reuse_preserves_order(count):
    from native_runner.training.v4.frozen_teacher import SpatialRows

    def encoder(explicit, memory, position, extent, radius, mask):
        return explicit + mask[:, None, None, :], memory * mask[..., None]

    inputs = [torch.zeros(count, 1, 1, 1), torch.arange(count).view(count, 1, 1),
              *[torch.zeros(count, 1) for _ in range(3)], torch.zeros(count, 1, dtype=torch.bool)]
    inputs[0][4] = 7
    inputs[-1][[0, 11, count - 1]] = True
    expected = encoder(*inputs)
    actual = SpatialRows(encoder)(*inputs)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right)


@torch.inference_mode()
def test_frozen_teacher_mixed_wait_and_act():
    from dataclasses import fields

    from native_runner.tests.test_training_v4_model import _batch, _model
    from native_runner.training.v4 import frozen_teacher

    torch.manual_seed(50)
    teacher = _model().eval()
    teacher.set_ppo_rollout_sampling(False)
    teacher.gate_head[-1].bias.copy_(torch.tensor([-100., 100.]))
    observations = _batch(1).index_select(torch.zeros(4, dtype=torch.long))
    observations.candidates.mask[::2] = False
    start = torch.tensor([True, False, False, True])
    state = teacher.initial_state(4)
    state.hidden.normal_()
    expected = teacher.sample_for_ppo_rollout(observations, state, episode_start=start, validate=False)
    assert expected.actions.gate.tolist() == [0, 1, 0, 1]
    frozen_teacher.prepare(teacher)
    actions, next_state = frozen_teacher.decide(teacher, observations.trim_il_padding(), state, start)
    for field in fields(actions):
        assert torch.equal(getattr(expected.actions, field.name), getattr(actions, field.name))
    torch.testing.assert_close(next_state.hidden, expected.next_state.hidden)
    torch.testing.assert_close(next_state.cell, expected.next_state.cell)


def test_pack_views_matches_padding_and_cropping():
    from dataclasses import fields

    from native_runner.tests.test_training_v4_model import _batch
    from native_runner.tests.test_training_v4_padding import _assert_identical, _effects

    left, right = _batch(1), _batch(1)
    left.active_effects = _effects(0)
    right.active_effects = _effects(2)
    right.match_scalars.fill_(5)
    edges = left.relation_edges
    left.relation_edges = type(edges)(**{f.name: getattr(edges, f.name)[:, :1] for f in fields(edges)})
    rows = left, right
    expected = batch.concatenate_padded_tensor_records(rows).trim_il_padding()
    _assert_identical(batch._pack_views(rows), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_teacher_input_preserves_trimmed_batches(device):
    from native_runner.tests.test_training_v4_model import _batch
    from native_runner.tests.test_training_v4_padding import _assert_identical, _effects

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    rows = [_batch(1) for _ in range(5)]
    rows[0].active_effects = _effects(0)
    rows[3].active_effects = _effects(2)
    rows[3].events.source_group_index[0, 0] = 3
    rows[3].groups.child_mask[0, 2] = True
    rows[4].explicit_spatial_planes[0, 0, 0, 0] = 0.125
    parts = [batch._pack_views(rows[:2]), batch._pack_views(rows[2:])]
    unpacked = [_shared_part(part) for part in parts]
    staging = batch._TeacherInput(device)
    for views, wire in ((parts, unpacked), (parts[::-1], unpacked[::-1]), (parts[:1], unpacked[:1])):
        expected = batch.concatenate_padded_tensor_records(tuple(views))
        _assert_identical(staging.pack(wire).to("cpu"), expected)


def test_cpp_teacher_padding_keeps_empty_axes_and_fills_multidimensional_tails():
    from fl_royale.reward_host import ops

    fragments = (np.arange(4, dtype=np.int64).reshape(1, 2, 2), np.full((2, 1, 3), 7, dtype=np.int64))
    empty = (np.empty((1, 0, 3), dtype=np.int64), np.empty((2, 0, 3), dtype=np.int64))
    storage = np.empty(512, np.uint8)
    parts = []
    for a, b in zip(fragments, empty, strict=True):
        data = np.zeros(512, np.uint8)
        size = ops().write_teacher(data, [a, b])
        parts.append(data[:size])
    _, layout = ops().pack_teacher(parts, [1, 2], (-1, None), lambda _: storage)
    actual = [np.ndarray(shape, dtype=dtype, buffer=storage, offset=offset)
              for offset, _, shape, dtype in layout]
    expected = np.full((3, 2, 3), -1, dtype=np.int64)
    expected[:1, :, :2] = fragments[0]
    expected[1:, :1, :] = fragments[1]
    np.testing.assert_array_equal(actual[0], expected)
    assert actual[1].shape == (3, 0, 3)


def test_teacher_column_contract_rejects_bad_metadata_before_reserving():
    host = batch.host_ops()

    def block(array):
        storage = np.zeros(256, np.uint8)
        return storage[:host.write_teacher(storage, [array])]

    def unexpected(_):
        pytest.fail("坏分片不应进入锁页分配")

    valid = block(np.ones((1, 3), np.int64))
    for index, value in ((0, 3), (1, 0), (1, 7), (2, 0), (3, -1), (3, 65537), (3, 100)):
        corrupt = valid.copy()
        corrupt.view(np.int64)[index] = value
        with pytest.raises(ValueError):
            host.pack_teacher([corrupt], [1], (None,), unexpected)
    for other in (block(np.zeros((1, 2), np.int64)), block(np.ones((1, 3), np.float32))):
        with pytest.raises(ValueError):
            host.pack_teacher([valid, other], [1, 1], (None,), unexpected)
    with pytest.raises(ValueError, match="超限"):
        host.pack_teacher([block(np.empty((1, 0, 65536), np.int64)), block(np.empty((1, 65536, 0), np.int64))],
                          [1, 1], (0,), unexpected)
    with pytest.raises(ValueError, match="类型"):
        block(np.zeros(1, np.float64))
    with pytest.raises(ValueError, match="连续性"):
        block(np.arange(8, dtype=np.float32)[::2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.inference_mode()
def test_teacher_input_preserves_sample_and_recurrent_state():
    from dataclasses import fields

    from native_runner.tests.test_training_v4_model import _batch, _model
    from native_runner.training.v4 import frozen_teacher

    teacher = frozen_teacher.prepare(_model().eval().cuda())
    teacher.set_ppo_rollout_sampling(True)
    teacher.gate_head[-1].bias.copy_(torch.tensor([-10., 10.], device="cuda"))
    left, right = _batch(2), _batch(3)
    right.candidates.mask[1] = False
    original = [batch._pack_views((part,)) for part in (left, right)]
    payloads = [_shared_part(part) for part in original]
    expected = batch.concatenate_padded_tensor_records(tuple(original)).to_model_input("cuda")
    actual = batch._TeacherInput("cuda").pack(payloads)
    state = teacher.initial_state(5, device="cuda")
    state.hidden.normal_()
    first = torch.tensor([True, False, True, False, False], device="cuda")

    torch.manual_seed(52)
    expected_actions, expected_state = frozen_teacher.decide(teacher, expected, state, first)
    expected_random = torch.cuda.get_rng_state()
    torch.manual_seed(52)
    actions, next_state = frozen_teacher.decide(teacher, actual, state, first)
    assert torch.equal(torch.cuda.get_rng_state(), expected_random)
    for item in fields(actions):
        assert torch.equal(getattr(actions, item.name), getattr(expected_actions, item.name))
    for item in fields(next_state):
        torch.testing.assert_close(getattr(next_state, item.name), getattr(expected_state, item.name), rtol=0, atol=0)


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_teacher_decoder_keeps_selected_actions_and_random_state(device, sample):
    from dataclasses import fields

    from native_runner.tests.test_training_v4_model import _batch, _model

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    model = _model().eval().to(device)
    model.set_ppo_rollout_sampling(sample)
    model.continue_head[-1].bias.copy_(torch.tensor([-10., 10.], device=device))
    observations = _batch(6).to(device)
    context = model(observations, model.initial_state(6, device=device), validate=False)
    rows = torch.tensor([0, 2, 5], device=device)
    random_state = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    torch.manual_seed(116)
    expected = model._select_action(
        observations.index_select(rows), context.index_select(rows), sample=sample, validate=False, preselected_act=True,
    ).actions
    expected_state = random_state()
    torch.manual_seed(116)
    actual = model.decode_teacher_actions(observations, context, rows)
    assert torch.equal(random_state(), expected_state)
    for item in fields(expected):
        assert torch.equal(getattr(actual, item.name), getattr(expected, item.name))


class _Pipe:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.received = []

    def poll(self, timeout):
        return True

    def recv(self):
        return next(self.messages)

    def send(self, data):
        self.received.append(data)


def test_advance_waits_for_receipts_and_preserves_sampling_order():
    from threading import Lock

    first = _Pipe(({0: "step 1 130 5", 3: "step 4 130 5"}, 2, None),
                  ({3: "status 4 135"}, 2, None), ({}, 1, ([0], 128)))
    early = _Pipe(({}, 2, ([1, 3], 192)))
    done = _Pipe(({}, 0, None))
    seen = []

    def reply(wire):
        cmds = wire.removeprefix("roll v4 ").split("\t")
        assert len(cmds) == batch.WIDTH
        seen.append([(i, c) for i, c in enumerate(cmds) if c])
        return b"first\nsecond\n" if len(seen) == 1 else b"terminal\n"

    ready, _ = batch._advance(_shared_bridge(reply), Lock(), {0: first, 1: early, 2: done}, frames=bytearray(64))
    assert list(ready) == [0, 1]
    assert ready[0] == (first, [0], 128)
    assert ready[1] == (early, [1, 3], 192)
    assert seen == [[(0, "step 1 130 5"), (3, "step 4 130 5")], [(3, "status 4 135")]]
    assert first.received == [{0: (0, 5), 3: (6, 12)}, {3: (0, 8)}]
    assert not early.received and not done.received


@pytest.mark.parametrize("slots", [[0, 0], [2, 1], [-1, 0], [0, batch.REWARD_TRAINING.span], [1]])
def test_advance_rejects_inconsistent_live_worlds(slots):
    from threading import Lock

    with pytest.raises(RuntimeError, match="槽位"):
        batch._advance(None, Lock(), {0: _Pipe(({}, 2, (slots, b"bad")))})


def test_worker_cannot_overwrite_other_worlds_or_silence_exceptions():
    from threading import Lock

    for message in (({32: "step"}, 1, None), ({0: "step"}, 0, None), ({}, 0, ([0], 1))):
        with pytest.raises(RuntimeError, match="槽位"):
            batch._advance(None, Lock(), {0: _Pipe(message)})
    with pytest.raises(RuntimeError, match="异常中止"):
        batch._advance(None, Lock(), {0: _Pipe((None, 0, "异常中止"))})


def test_reward_worlds_and_last_worker():
    from threading import Lock

    layout = batch.REWARD_TRAINING
    with pytest.raises(RuntimeError, match="共享区"):
        batch._advance(None, Lock(), {0: _Pipe(({}, 1, ([0], b"obsolete")))})
    with pytest.raises(ValueError):
        batch.Layout(1024, 1, workers=16)
    assert layout.span * layout.workers == 1024
    assert layout.lanes == 1
    commands = ["configure {}"] * 1024

    def open_worlds(wire):
        assert wire.count("\t") == 1023
        return b"".join(b'{"generation":%d}\n' % i for i in range(1024))

    assert len(list(batch.exchange(SimpleNamespace(batch_request=open_worlds), commands, True, layout))) == 1024
    with pytest.raises(ValueError):
        batch.exchange(None, commands[:-1], True, layout)

    def reply(wire):
        assert wire.removeprefix("roll v4 ").split("\t") == [""] * 1023 + ["status"]
        return b"terminal\n"

    last_slot = layout.span - 1
    last = _Pipe(({last_slot: "status"}, 1, None), ({}, 0, None))
    ready, _ = batch._advance(_shared_bridge(reply), Lock(), {layout.workers - 1: last}, layout, frames=bytearray(64))
    assert not ready and last.received == [{last_slot: (0, 8)}]


def test_only_two_teacher_distillation_allows_smaller_batches():
    assert batch.Layout(256, 2).span == 8
    with pytest.raises(ValueError, match="1024"):
        batch.Layout(256, 1)
    assert not hasattr(batch, "run_native")
    with pytest.raises(ValueError, match="1024"):
        batch.Layout(1024, 0)


def test_single_teacher_wait_updates_history_once_without_decoding(monkeypatch):
    waits = []
    view = SimpleNamespace(
        start_episode=lambda *args, **kwargs: None,
        tensorize=lambda x, validate: x,
        record_wait=lambda: waits.append(1),
    )
    monkeypatch.setattr(batch, "local_tensorizer", lambda *_: view)
    monkeypatch.setattr(batch, "decode_action_sequence_v4", lambda *_a, **_k: pytest.fail("等待不应解码"))
    actors = batch.Actors(SimpleNamespace(episode_config=None), {1: 42}, {}, (1,))
    wait = SimpleNamespace(gate=torch.tensor(0), micro_action_count=torch.tensor(0))
    for _ in range(2):
        task = greenlet.greenlet(actors.decide)
        assert task.switch({1: 42}, True) == (42,)
        assert task.switch(wait) == {1: ()}
    assert waits == [1]


@pytest.mark.parametrize("owners", [(0,), (1,), (0, 1)])
def test_teacher_lane_tracks_owner(monkeypatch, owners):
    recorded = []
    class View:
        catalog = deck = card_costs = ability_id_by_vocab_id = config = None
        perspective = SimpleNamespace(horizontal_mirror=False, hand_slot_permutation=None)

        def __init__(self, _, actor_owner):
            self.owner = actor_owner

        def start_episode(self, observation, initial_elixir):
            assert observation == self.owner

        def tensorize(self, observation, validate):
            return SimpleNamespace(candidates=observation)

        def record_action(self, seq, row, validate):
            recorded.append((self.owner, seq.lane, row.candidates))

    monkeypatch.setattr(batch, "local_tensorizer", View)
    monkeypatch.setattr(batch, "decode_action_sequence_v4",
                        lambda seq, candidates, **kw: SimpleNamespace(actions=seq.lane))
    obs = {0: 0, 1: 1}
    actors = batch.Actors(SimpleNamespace(episode_config=None), obs, {}, owners)
    task = greenlet.greenlet(actors.decide)
    assert tuple(x.candidates for x in task.switch(obs, True)) == owners
    actions = SimpleNamespace(narrow_batch=lambda lane, size: SimpleNamespace(lane=lane, gate=torch.tensor(1)))
    if len(owners) == 1:
        actions = actions.narrow_batch(0, 1)
    assert task.switch(actions) == {owner: lane for lane, owner in enumerate(owners)}
    assert recorded == [(owner, lane, owner) for lane, owner in enumerate(owners)]


@pytest.mark.parametrize("owner,cell", [(0, (17, 31)), (1, (0, 0))])
def test_receipt_waits_for_rotation_in_student_view(monkeypatch, owner, cell):
    from fl_royale.on_device.python.replay_policy import Hog26Policy

    world = batch.World({})
    policy = object.__new__(Hog26Policy)
    policy.pending, policy.previous, policy.cards, policy.tick = {}, {}, {42: 2}, 0
    history = []
    policy.append = lambda *event: history.append(event)
    world.policies[owner] = policy
    monkeypatch.setattr(batch._Fl16OfflineBackend, "queue_hand_action_at",
                        lambda *args: {"cardId": 42, "executeTick": 131})

    def observe(tick, slots):
        hand = [{"deckSlot": i, "cardId": 42 + i} for i in slots]
        policy.observe_rotation([{"owner": 1, "hand": hand}], tick)

    observe(130, range(4))
    world.queue_hand_action_at(SimpleNamespace(owner=owner, x=0, y=0))
    observe(131, range(4))
    assert not history
    observe(132, range(1, 5))
    assert history == [(2, 2, 1 + cell[0] + 18 * cell[1], 131)]
    assert not policy.pending


def test_reward_policies_share_deployed_sampling():
    import numpy as np

    from fl_royale.on_device.python.replay_policy import Hog26Policy
    from fl_royale.reward_host import ops
    from fl_royale.student_batch import BatchedPolicy

    scores = np.full(124, -np.inf, dtype=np.float32)
    scores[[0, 1, 3, 11]] = [0, -1, 1, 2]
    context = np.arange(64, dtype=np.float32)
    deployed = object.__new__(Hog26Policy)
    student = object.__new__(BatchedPolicy)
    student.trace = ops().DecisionTrace(1)
    student.last_frame = 130
    student.boundary_checks = student.boundary_changes = 0
    for policy in (deployed, student):
        policy.rng = np.random.default_rng(7)
    chosen = deployed.sample_joint(scores, context)
    assert student.sample_joint(scores, context) == chosen
    assert student.decisions == 1 and student.rng.bit_generator.state == deployed.rng.bit_generator.state
    np.testing.assert_array_equal(student.trace.actions(), [[130, chosen]])
    score = student.trace.reduce(np.ones((1, 2)))[0, 0]
    np.testing.assert_allclose(score[:-1], score[-1] * context.astype(float))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.inference_mode()
def test_reward_teacher_uses_mobile_decoder_per_world(monkeypatch):
    """交换工作组顺序并跳过未参与的世界，核对端上采样、动作回传和记忆的归属。"""
    from fl_royale.reward_match import TeacherDraws
    from native_runner.tests.test_training_v4_model import _batch, _model
    from native_runner.training.v4 import frozen_teacher

    monkeypatch.setattr(batch, "TEACHER_FORWARD_ROWS", 2)
    torch.manual_seed(41)
    model = frozen_teacher.prepare(_model().eval().cuda())
    model.gate_head[-1].bias.copy_(torch.tensor([-10., 10.], device="cuda"))
    layout = batch.REWARD_TRAINING
    seeds = [120345 + i * 7919 for i in range(layout.width)]
    draws = TeacherDraws(seeds)
    reference = TeacherDraws(seeds)
    state = model.initial_state(layout.width, device="cuda")
    first = torch.ones(layout.width, device="cuda", dtype=torch.bool)
    stage = batch._TeacherInput("cuda")
    for plan in ({1: [0, 3], 0: [7]}, {0: [7], 1: [3]}):
        memory, active, answers, ids, parts = {}, {}, [], [], []
        for worker, slots in plan.items():
            data, size = _shared_part(batch._pack_views((_batch(len(slots)),)))
            parts.append((data, size))
            memory[worker] = data
            ids.extend(worker * layout.span + slot for slot in slots)
            active[worker] = (SimpleNamespace(send_bytes=lambda value, out=answers: out.append(bytes(value))), slots, len(data))
        index = torch.tensor(ids, device="cuda")
        expected = model.act_with_uniforms(
            stage.pack(parts), state.index_select(index), episode_start=first[index],
            uniforms=torch.tensor(reference.take(ids), device="cuda"), action_temperature=0.05,
        )
        assert batch._infer(model, active, memory, state, first, layout, stage, draws) == len(ids)
        assert b"".join(answers) == batch._pack_actions(expected.actions).numpy().tobytes()
        torch.testing.assert_close(state.hidden[index], expected.next_state.hidden)
        torch.testing.assert_close(state.cell[index], expected.next_state.cell)
        assert not first[index].any() and first[0]
    np.testing.assert_array_equal(draws.states, reference.states)
