"""FL Royale 满批离线采集。每个协程独占一个原生世界及其双方公共历史。"""
import gc
import mmap
import multiprocessing as mp
import re
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, fields
from functools import cache, lru_cache
from itertools import batched
from threading import Lock
from types import SimpleNamespace
from typing import get_type_hints

import greenlet
import numpy as np
import orjson
import torch

from fl_royale.on_device.python.local_v16 import local_bundle, local_tensorizer
from fl_royale.reward_host import ops as host_ops
from fl_royale.training import WIDTH, environment
from native_runner.contracts import TowerStateV1

from . import frozen_teacher
from .decoding import decode_action_sequence_v4
from .offline_backend_fl16 import MAX_BATCH_BYTES, _Fl16OfflineBackend, _training_snapshot
from .tensors import (
    ActionSequenceV4,
    UniversalSemanticBatchV4,
    concatenate_padded_tensor_records,
    concatenate_tensor_records,
    tensor_padding_value,
)

WORKERS = 32
# 仅限制单次前向的临时张量，原生世界与两侧记忆始终全部驻留。
TEACHER_FORWARD_ROWS = 256
_COMMAND_SEPARATOR = re.compile(r"[\t\n\r\x00]")

# 全部构造参数参与键，包括血量、激活状态、兵种、护盾和带拍号的来源证据。
# 缓存仅在采集子进程内使用，不持有环境、原始帧或任一方的私有信息。
_tower_state = lru_cache(maxsize=2048, typed=True)(TowerStateV1)


@dataclass(frozen=True)
class Layout:
    width: int
    lanes: int
    workers: int = WORKERS

    def __post_init__(self):
        # 只有双教师示范蒸馏另有小批次。奖励对局始终一批建立全部世界。
        if (self.lanes not in (1, 2) or (self.width != WIDTH and (self.width, self.lanes) != (256, 2))
                or self.workers <= 0 or self.workers % 2 or self.width % self.workers
                or (self.lanes == 1 and self.workers != WORKERS)):
            raise ValueError("奖励对局必须满批建立 1024 个原生世界")

    @property
    def span(self):
        return self.width // self.workers


TRAINING = Layout(WIDTH, 2)
REWARD_TRAINING = Layout(WIDTH, 1)


class World(_Fl16OfflineBackend):
    """把单局同步调用挂起，交给批次调度器。保留原后端的帧、动作和结果检查。"""

    def __init__(self, identity, frames=None):
        super().__init__()
        self.identity = self._identity = identity
        self.frames = frames
        self.policies = {}
        self.policy_receipts = None

    def queue_hand_action_at(self, action, *args, **kwargs):
        receipt = super().queue_hand_action_at(action, *args, **kwargs)
        if self.policy_receipts is not None:
            self.policy_receipts[action.owner].append((action, receipt))
        policy = self.policies.get(action.owner)
        if policy is not None:
            x, y = action.x, action.y
            if action.owner == 0:
                x, y = 17999 - x, 31999 - y
            policy.pending[receipt["cardId"]] = (receipt["executeTick"], x, y)
        return receipt

    def queue_ability_action_at(self, action, *args, **kwargs):
        receipt = super().queue_ability_action_at(action, *args, **kwargs)
        if self.policy_receipts is not None and action.owner not in self.policies:
            self.policy_receipts[action.owner].append((action, receipt))
        return receipt

    def _request(self, command):
        payload = greenlet.getcurrent().parent.switch(command)
        if isinstance(payload, tuple):
            begin, end = payload
            payload = self.frames[begin:end]
        reply = orjson.loads(payload)
        if reply.get("ok") is not True:
            raise RuntimeError(f"原生训练请求失败 {reply}")
        return reply


class RewardWorld(World):
    def create_match(self, match):
        raw = super().create_match(match)
        self.training_evidence["initial_tick"] = raw["tick"]
        return raw

    def observe_atomic(self):
        # 此工作进程的对局私有持有原子帧。下一拍替换字典，局中策略只读本拍。
        raw = self._last
        if raw is None:
            return super().observe_atomic()
        return SimpleNamespace(ordinary=raw, snapshot=_training_snapshot(raw, self._generation))


class Actors:
    def __init__(self, env, observations, initial, owners=(0, 1)):
        self.owners = owners
        self.waiting = [False, False]
        self.views = [local_tensorizer(env.episode_config, i) for i in owners]
        for i, view in zip(self.owners, self.views, strict=True):
            # 冻结教师只读张量，合批时已拷贝。每个视角独占缓存。
            view.reuse_readonly_tensors = True
            view.start_episode(observations[i], initial_elixir=initial)

    def decide(self, observations, ready):
        rows = tuple(v.tensorize(observations[i], validate=False) for i, v in zip(self.owners, self.views, strict=True))
        if not ready:
            return None
        actions = greenlet.getcurrent().parent.switch(rows)
        result = {}
        for lane, (i, view) in enumerate(zip(self.owners, self.views, strict=True)):
            seq = actions if len(self.owners) == 1 else actions.narrow_batch(lane, 1)
            waiting = seq.gate.item() == 0 and seq.micro_action_count.item() == 0
            if waiting and len(self.owners) == 1:
                # 单教师对局本拍已预置等待，动作历史只在出手转等待时变化。
                if not self.waiting[i]:
                    view.record_wait()
                self.waiting[i] = True
                result[i] = ()
                continue
            decoded = decode_action_sequence_v4(
                seq, rows[lane].candidates, row=0, observation=observations[i], catalog=view.catalog,
                deck=view.deck, card_costs=view.card_costs, ability_id_by_vocab_id=view.ability_id_by_vocab_id,
                horizontal_mirror=view.perspective.horizontal_mirror,
                hand_slot_permutation=view.perspective.hand_slot_permutation,
                config=view.config, base_latency_ticks=1, base_latency_ms=0., validate=False,
            )
            if not waiting or not self.waiting[i]:
                view.record_action(seq, rows[lane], validate=False)
            self.waiting[i] = waiting
            result[i] = decoded.actions
        return result

    def close(self):
        for view in self.views:
            view.end_episode()


# 父进程与采集器从同一份 V4 契约生成列顺序，不在管道上传输 Python 对象图。
def _teacher_schema():
    records = []
    padding = []
    variable = {"groups", "events", "active_effects", "relation_edges"}
    types = get_type_hints(UniversalSemanticBatchV4)
    for field in fields(UniversalSemanticBatchV4):
        cls = types[field.name]
        names = () if cls is torch.Tensor else tuple(item.name for item in fields(cls))
        records.append((field.name, cls, names))
        if not names:
            padding.append(None)
        else:
            padding.extend(tensor_padding_value(cls, name) if field.name in variable else None for name in names)
    return records, tuple(padding)


_TEACHER_RECORDS, _TEACHER_PADDING = _teacher_schema()


def _write_teacher(batch, memory):
    arrays = []
    for key, _, names in _TEACHER_RECORDS:
        value = getattr(batch, key)
        if names:
            arrays.extend(getattr(value, name).contiguous().numpy() for name in names)
        else:
            arrays.append(value.contiguous().numpy())
    return host_ops().write_teacher(np.frombuffer(memory, np.uint8), arrays)


def _pack_views(rows):
    # 工作进程的分组和事件张量仍为固定宽度，只对齐原生动态记录。
    cls = type(rows[0])
    values = {}
    for field in fields(cls):
        parts = tuple(getattr(row, field.name) for row in rows)
        if field.name in ("active_effects", "relation_edges"):
            values[field.name] = concatenate_padded_tensor_records(parts)
        elif isinstance(parts[0], torch.Tensor):
            values[field.name] = torch.cat(parts)
        else:
            values[field.name] = concatenate_tensor_records(parts)
    return cls(**values).trim_il_padding()


class _TeacherInput:
    """直接在锁页缓冲区汇总各工作进程的观测，整批只上传一次。"""

    def __init__(self, device):
        self.device = torch.device(device)
        self.storage = torch.empty(0, dtype=torch.uint8)
        self.pack_fields = host_ops().pack_teacher

    def _reserve(self, used):
        if used > self.storage.numel():
            capacity = 1 << (used - 1).bit_length()
            self.storage = torch.empty(capacity, dtype=torch.uint8, pin_memory=self.device.type == "cuda")
        return self.storage.numpy()

    def pack(self, parts):
        blocks, counts = zip(*parts, strict=True)
        used, layout = self.pack_fields(blocks, counts, _TEACHER_PADDING, self._reserve)
        uploaded = self.storage[:used].to(self.device, non_blocking=True)
        tensors = (uploaded[offset:offset + size].view(_torch_dtype(dtype)).view(shape)
                   for offset, size, shape, dtype in layout)
        values = {}
        for key, cls, names in _TEACHER_RECORDS:
            values[key] = cls(**{name: next(tensors) for name in names}) if names else next(tensors)
        return UniversalSemanticBatchV4(**values)

@cache
def _torch_dtype(dtype):
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype


def _pack_actions(sequence: ActionSequenceV4):
    """V4 固定两个微动作。六个整数字段一次拷回主机，按世界范围回传。"""
    rows = sequence.gate.shape[0]
    parts = (sequence.gate, sequence.micro_action_count, sequence.candidate_index,
             sequence.candidate_uid, sequence.target_cell, sequence.delay_offset_bin)
    for i, part in enumerate(parts):
        if part.dtype != torch.int64 or part.shape != ((rows,) if i < 2 else (rows, 2)):
            raise ValueError("教师动作字段类型或形状不符")
    return torch.cat((parts[0][:, None], parts[1][:, None], *parts[2:]), dim=1).cpu()


def _receive_actions(conn, count):
    # 每次接收独立持有存储，避免前一窗口保留的动作切片被下一次回包覆盖。
    rows = torch.empty((count, 10), dtype=torch.int64)
    data = memoryview(rows.numpy()).cast("B")
    if conn.recv_bytes_into(data) != len(data):
        raise RuntimeError("教师动作回包长度与存活视角数不符")
    return ActionSequenceV4(rows[:, 0], rows[:, 1], rows[:, 2:4], rows[:, 4:6], rows[:, 6:8], rows[:, 8:10])


def _worker(conn, memory, start, job, config, identity, layout, frames):
    try:
        torch.set_num_threads(1)
        # 工作进程生命周期仅一批，避免每个窗口遍历继承的常驻目录与历史帧。
        gc.freeze()
        gc.set_threshold(100_000, 30, 30)
        placements, runtime_placements = {}, {}

        # 首次建局走独立字节串，之后只传偏移。协程切回前已由 orjson 解码，
        # 下一次 conn.send 才允许主进程覆盖本组的共享区。
        frame_view = memoryview(frames).toreadonly()

        def play(slot):
            backend_type = RewardWorld if layout == REWARD_TRAINING else World
            backend = backend_type(identity, frame_view)
            env = environment(backend, config)
            # 相同冻结规则下共享只读掩码。键含阵营、形态、倒塔路线、实时占位与未知建筑。
            env._placement_mask_cache = placements
            # 运行时条目还绑定原掩码对象、费用、原生形态和可负担标志。
            env._runtime_placement_cache = runtime_placements
            env._tower_state = _tower_state
            job(start + slot, env)

        running = {i: greenlet.greenlet(play) for i in range(layout.span)}
        pending = {}
        inputs = dict.fromkeys(running)
        while True:
            for i, arg in inputs.items():
                current = running[i]
                try:
                    value = current.switch(arg if current else i)
                except Exception as exc:
                    raise RuntimeError(f"世界 {start + i} 采集失败") from exc
                if current.dead:
                    del running[i]
                    pending.pop(i, None)
                else:
                    pending[i] = value
            requests = {i: val for i, val in pending.items() if isinstance(val, str)}
            if not running:
                conn.send((requests, 0, None))
                return
            if requests:
                conn.send((requests, len(running), None))
                inputs = conn.recv()
                if inputs.keys() != requests.keys():
                    raise RuntimeError("原生回复槽位与请求不符")
            else:
                slots = sorted(running)
                if isinstance(pending[slots[0]], np.ndarray):
                    from fl_royale.student_batch import INPUT, OUTPUT
                    if any(not isinstance(pending[i], np.ndarray) or pending[i].shape != (INPUT,) for i in slots):
                        raise RuntimeError("学生批次与教师请求混杂")
                    scored = [i for i in slots if pending[i][2]]
                    np.stack([pending[i] for i in slots], out=np.ndarray((len(slots), INPUT), np.float32, buffer=memory))
                    conn.send(({}, len(slots), (slots, None)))
                    if conn.recv() != len(scored):
                        raise RuntimeError("学生回包槽位不完整")
                    answers = np.ndarray((len(scored), OUTPUT), np.float32, buffer=memory)
                    inputs = dict.fromkeys(slots)
                    inputs.update(zip(scored, answers, strict=True))
                    continue
                if any(len(pending[i]) != layout.lanes for i in slots):
                    raise ValueError("教师视角数量与排程不符")
                batch = _pack_views(tuple(row for i in slots for row in pending[i]))
                used = _write_teacher(batch, memory)
                conn.send(({}, len(slots), (slots, used)))
                actions = _receive_actions(conn, len(slots) * layout.lanes)
                inputs = {i: actions.narrow_batch(layout.lanes * j, layout.lanes) for j, i in enumerate(slots)}
    except BaseException:
        conn.send((None, 0, traceback.format_exc()))
        raise
    finally:
        conn.close()


def _receive(conn):
    if not conn.poll(180):
        raise TimeoutError("离线采集进程未响应")
    requests, count, views = conn.recv()
    if requests is None:
        raise RuntimeError(views)
    return requests, count, views


def _frame_offsets(frames, size, expected):
    """分发前检查完整批次。只扫描本次有效区，拒绝缺行、空行和多余尾部。"""
    offsets = []
    start = 0
    for _ in range(expected):
        end = frames.find(b"\n", start, size)
        if end <= start:
            raise RuntimeError("原生批次回复缺失或重复")
        offsets.append((start, end))
        start = end + 1
    if start != size:
        raise RuntimeError("原生批次回复缺失或重复")
    return iter(offsets)


def exchange(native, commands, opening, layout=TRAINING, *, frames=None):
    if len(commands) != layout.width or not any(commands):
        raise ValueError(f"必须使用完整的 {layout.width} 槽位表")
    if any(_COMMAND_SEPARATOR.search(cmd) for cmd in commands if cmd):
        raise ValueError("请求中含非法分隔符")
    if not opening:
        if frames is None:
            raise ValueError("逐拍推进必须使用本组的共享帧缓冲区")
        wire = "roll v4 " + "\t".join(commands)
        size = native.batch_request_into(wire, frames)
        return _frame_offsets(frames, size, sum(map(bool, commands)))
    # 建局只发生一次，回复跨两个调度组，不能引用任一组随后会覆盖的共享区。
    if not all(cmd.startswith("configure ") for cmd in commands):
        raise ValueError(f"首次必须同时建立 {layout.width} 局")
    wire = "group 5 " + "\t ".join(cmd[10:] for cmd in commands)
    replies = native.batch_request(wire).splitlines()
    if len(replies) != layout.width:
        raise RuntimeError("原生批次回复缺失或重复")
    ids = [orjson.loads(line)["generation"] for line in replies]
    if len(set(ids)) != layout.width:
        raise RuntimeError("建局代号重复")
    return iter(replies)


@torch.inference_mode()
def _infer(teacher, active, memory, state, first, layout, teacher_input, teacher_draws):
    # 按固定世界编号取回记忆。提前终局只会缩短当前推理批次，不会移动别局的记忆。
    parts, indices, destinations = [], [], []
    for worker, (conn, slots, meta) in active.items():
        if type(meta) is not int or not 0 < meta <= len(memory[worker]):
            raise RuntimeError("教师观测分片长度异常")
        count = layout.lanes * len(slots)
        parts.append((np.frombuffer(memory[worker], np.uint8, count=meta), count))
        destinations.append((conn, len(indices), count))
        indices.extend(layout.lanes * (worker * layout.span + i) + side
                       for i in slots for side in range(layout.lanes))
    batch = teacher_input.pack(parts)
    ids = torch.tensor(indices, device="cuda")
    current, start = state.index_select(ids), first.index_select(0, ids)
    if layout == REWARD_TRAINING:
        # 与手机 ONNX 导出调用相同的解码器，随机流只随本局的决策拍推进。
        draws = torch.as_tensor(teacher_draws.take(indices), device=ids.device)
        sequences, states = [], []
        for offset in range(0, len(ids), TEACHER_FORWARD_ROWS):
            count = min(TEACHER_FORWARD_ROWS, len(ids) - offset)
            result = teacher.act_with_uniforms(
                batch.narrow_batch(offset, count), current.narrow_batch(offset, count),
                episode_start=start[offset:offset + count], uniforms=draws[offset:offset + count],
            )
            sequences.append(result.actions)
            states.append(result.next_state)
            del result
        sequence = concatenate_tensor_records(tuple(sequences))
        next_state = concatenate_tensor_records(tuple(states))
    else:
        sequence, next_state = frozen_teacher.decide(teacher, batch, current, start)
    state.hidden.index_copy_(0, ids, next_state.hidden)
    state.cell.index_copy_(0, ids, next_state.cell)
    first.index_fill_(0, ids, False)
    # 拷回动作会等待本批 CUDA 工作完成，下次调用才复用锁页输入。
    actions = _pack_actions(sequence).numpy()
    for conn, offset, count in destinations:
        conn.send_bytes(memoryview(actions[offset:offset + count]).cast("B"))
    return len(indices)


def _infer_student(student, ready, memory, layout):
    from fl_royale.student_batch import INPUT, OUTPUT
    parts, indices, sizes = [], [], []
    for worker, (_, slots, meta) in ready.items():
        if meta is not None:
            raise RuntimeError("学生推理批次混入教师请求")
        packets = np.ndarray((len(slots), INPUT), np.float32, buffer=memory[worker])
        parts.append(packets)
        sizes.append(int(np.count_nonzero(packets[:, 2])))
        indices.extend(worker * layout.span + i for i in slots)
    output = student.forward(indices, np.concatenate(parts))
    if output.shape != (sum(sizes), OUTPUT):
        raise RuntimeError("学生输出缺行")
    offset = 0
    for (worker, (conn, _, _)), count in zip(ready.items(), sizes, strict=True):
        if count:
            target = np.ndarray((count, OUTPUT), np.float32, buffer=memory[worker])
            target[:] = output[offset:offset + count]
            offset += count
        conn.send(count)
    return len(indices), offset


def _advance(native, lock, workers, layout=TRAINING, opening=False, *, frames=None):
    """每个进程独占管道。收到全部原生回执后才能参加当前窗口的推理。"""
    ready = {}
    pending = dict(workers)
    bridge = 0.
    while pending:
        commands = [""] * layout.width
        for worker, conn in list(pending.items()):
            requests, count, views = _receive(conn)
            if (type(count) is not int or not len(requests) <= count <= layout.span
                    or any(type(i) is not int or not 0 <= i < layout.span for i in requests)
                    or (views is not None and (requests or not count))):
                raise RuntimeError("采集进程请求和存活槽位不符")
            if not count:
                del pending[worker]
            elif not requests:
                if views is None:
                    raise RuntimeError("缺少存活世界的推理请求")
                slots, meta = views
                if len(slots) != count or slots != sorted(set(slots)) or slots[0] < 0 or slots[-1] >= layout.span:
                    raise RuntimeError("推理槽位与存活世界不符")
                if meta is not None and (type(meta) is not int or meta <= 0):
                    raise RuntimeError("教师观测必须使用共享区字节长度")
                ready[worker] = (conn, slots, meta)
                del pending[worker]
            else:
                for i, command in requests.items():
                    commands[worker * layout.span + i] = command
        if not pending and not opening:
            break
        with lock:
            before = time.monotonic()
            replies = exchange(native, commands, opening, layout, frames=frames)
            bridge += time.monotonic() - before
        for worker, conn in pending.items():
            offset = worker * layout.span
            conn.send({i: next(replies) for i in range(layout.span) if commands[offset + i]})
        if opening:
            break
    # 进程可能因等待出牌回执而乱序就绪，抽样顺序仍按世界编号。
    return dict(sorted(ready.items())), bridge


def _stop(process):
    process.join(timeout=0.05)
    if process.is_alive():
        process.terminate()
        process.join()
    process.close()


def run(native, config, job, load_teacher, progress, *, layout=TRAINING, load_student=None, teacher_draws=None):
    """一次建立全部世界。所有子进程启动后才允许主进程初始化 CUDA。"""
    if (layout == REWARD_TRAINING) != (teacher_draws is not None):
        raise ValueError("师生奖励对局需要端上逐局随机流")
    if native.identity["service"] != "fl16-local-batch":
        raise RuntimeError("完整观测批次仅支持本机独立训练场")
    if torch.cuda.is_initialized():
        raise RuntimeError("并发采集必须在独立进程中启动，不能继承已初始化的 CUDA")
    torch.set_num_threads(1)
    host_ops()
    local_bundle()
    ctx = mp.get_context("fork")
    with ExitStack() as stack:
        active, memory = {}, {}
        # 建局后两组可能交错推进，不能让先返回的组覆盖另一组还没读完的帧。
        groups = 2
        group_size = layout.workers // groups
        frames = [stack.enter_context(mmap.mmap(-1, MAX_BATCH_BYTES)) for _ in range(groups)]
        for worker in range(layout.workers):
            parent, child = ctx.Pipe()
            active[worker] = stack.enter_context(parent)
            memory[worker] = stack.enter_context(mmap.mmap(-1, 256 << 20))
            process = ctx.Process(target=_worker, args=(child, memory[worker], worker * layout.span,
                                                       job, config, native.identity, layout, frames[worker // group_size]))
            process.start()
            child.close()
            stack.callback(_stop, process)
        stack.callback(native.release_batch)
        if load_student is not None:
            # 采集子进程仍是单线程。主进程并行拼接老师的纯数据张量。
            torch.set_num_threads(4)
        teacher = frozen_teacher.prepare(load_teacher())
        teacher_input = _TeacherInput("cuda")
        student = load_student() if load_student else None
        student_rows = student_scored_rows = 0
        student_seconds = 0.
        state = teacher.initial_state(layout.width * layout.lanes, device="cuda")
        first = torch.ones(layout.width * layout.lanes, device="cuda", dtype=torch.bool)
        lock = Lock()
        started = time.monotonic()
        _, bridge = _advance(native, lock, active, layout, opening=True)
        progress("建局", layout.width, 0, time.monotonic() - started)
        inference = 0.
        views = windows = 0
        # 仅将原有两次显卡前向之间的等待重叠。全批同时建局，所有世界始终驻留。
        # 独立线程只处理各自的管道，共用原生连接按请求串行，主线程独占 CUDA。
        with ThreadPoolExecutor(max_workers=groups) as pool:
            def advance(workers, buffer):
                return pool.submit(_advance, native, lock, workers, layout, frames=buffer)

            futures = {
                advance(dict(group), buffer): index
                for index, (group, buffer) in enumerate(zip(batched(active.items(), group_size), frames, strict=True))
            }
            teacher_ready = {}
            teacher_order = deque(range(groups))
            teacher_turns = [0] * groups
            teacher_sizes = [0] * groups
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in sorted(completed, key=futures.__getitem__):
                    group = futures.pop(future)
                    ready, elapsed = future.result()
                    bridge += elapsed
                    if not ready:
                        teacher_order.remove(group)
                        teacher_sizes[group] = 0
                        continue
                    if next(iter(ready.values()))[2] is not None:
                        teacher_ready[group] = ready
                        continue
                    if student is None:
                        raise RuntimeError("没有加载学生推理模型")
                    before = time.monotonic()
                    rows, scored = _infer_student(student, ready, memory, layout)
                    student_rows += rows
                    student_scored_rows += scored
                    student_seconds += time.monotonic() - before
                    workers = {worker: data[0] for worker, data in ready.items()}
                    futures[advance(workers, frames[group])] = group
                # 保留教师原来逐拍、逐组的随机数顺序。已轮到的组一到齐即可推理。
                while teacher_order and teacher_order[0] in teacher_ready:
                    group = teacher_order[0]
                    teacher_order.rotate(-1)
                    ready = teacher_ready.pop(group)
                    before = time.monotonic()
                    rows = _infer(teacher, ready, memory, state, first, layout, teacher_input, teacher_draws)
                    inference += time.monotonic() - before
                    workers = {worker: data[0] for worker, data in ready.items()}
                    futures[advance(workers, frames[group])] = group
                    views += rows
                    teacher_sizes[group] = rows // layout.lanes
                    teacher_turns[group] += 1
                    if teacher_turns[group] > windows:
                        windows = teacher_turns[group]
                        if windows == 1 or windows % 20 == 0:
                            progress("老师推理", sum(teacher_sizes), windows, time.monotonic() - started)
        progress("等待落盘复核", 0, windows, time.monotonic() - started)
        return {
            "started": started,
            "bridge_seconds": bridge,
            "inference_and_packing_seconds": inference,
            "decision_windows": windows,
            "teacher_views": views,
            "student_windows": student_rows,
            "student_scored_windows": student_scored_rows,
            "student_seconds": student_seconds,
            "collection_seconds": time.monotonic() - started,
        }
