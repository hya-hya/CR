"""师生对局的学生批量前向。世界顺序、合法格过滤和随机流由各局独立维护。"""

import greenlet
import numpy as np
import torch
import triton
import triton.language as tl

from native_runner.training.replay252k import model, reinforcement
from native_runner.training.replay252k.training_core import ops

from .on_device.python import skill_policy
from .on_device.python.opponent_tracking import HORIZONS, OpponentTracker
from .reward_host import ops as host_ops
from .rewards import TowerPolicy
from .training import FIRST, STRIDE, tracking_rules

BOARD, EXTRA, PUBLIC, CARDS, HIDDEN = 82, 112, 16, 124, 192
FIELDS = (BOARD, EXTRA, 1, PUBLIC, CARDS, 4, 18)
OUTPUT = CARDS + 64 + 64 + HIDDEN
CHECK_WIDTH = CARDS + 64 + 4 * 576
# 同拍双方各至多轮转四张牌，另留一个起始标记。
EVENTS = 9
INPUT = 3 + 6 * EVENTS + sum(FIELDS)


@triton.jit
def _pack_score_rows(
    joint,
    scene,
    features,
    output,
    cards: tl.constexpr,
    scene_width: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    scene_end = cards + scene_width
    joint_values = tl.load(joint + row * cards + col, col < cards, other=0.0)
    scene_values = tl.load(scene + row * scene_width + col - cards, (col >= cards) & (col < scene_end), other=0.0)
    features_values = tl.load(
        features + row * (width - scene_end) + col - scene_end, (col >= scene_end) & (col < width), other=0.0
    )
    value = tl.where(col < cards, joint_values, tl.where(col < scene_end, scene_values, features_values))
    # Triton 在图内按 IEEE 754 规则检测 NaN。
    invalid = (value != value) | (value == float("inf")) | (((col == 0) | (col >= cards)) & (value == -float("inf")))  # noqa: PLR0124
    tl.store(output + row * (width + 1) + col, value, col < width)
    tl.store(output + row * (width + 1) + width, tl.max(invalid.to(tl.int32), axis=0))


def _checked_scores(joint, scene, features):
    # 决策分数、局面与落点输入已是连续 FP32。合并时直接生成每行的有限性校验位。
    width = joint.size(1) + scene.size(1) + features.size(1)
    packed = joint.new_empty((len(joint), width + 1))
    _pack_score_rows[(len(joint),)](
        joint, scene, features, packed, joint.size(1), scene.size(1), width, triton.next_power_of_2(width)
    )
    return packed


def public_state(tracker, tick):
    """只打包已公开的牌号。零是未知占位，未亮牌数缺证时为 -1。"""
    if tracker.tick != tick:
        raise ValueError("对手账本与决策拍不同步")
    state = np.zeros(18, np.int32)
    state[:2] = tracker.upper_raw, -1 if tracker.unseen is None else tracker.unseen
    state[2 : 2 + len(tracker.recent)] = tracker.recent
    if tracker.unseen is not None:
        for i, card in enumerate(tracker.revealed):
            state[6 + i] = tracker.vocabulary.get(card, 0)
    if len(tracker.cycling) > 4:
        raise ValueError("轮转记录超过四槽")
    for i, card in enumerate(tracker.cycling):
        state[14 + i] = tracker.vocabulary.get(card, 0)
    return state


class PublicBelief:
    """与端上 OpponentTracker.condition 共用费用表、回水时钟和首牌预测时域。"""

    def __init__(self, ids, device):
        vocabulary = {int(card): i for i, card in enumerate(ids, 2)}
        if len(ids) != CARDS - 2 or len(vocabulary) != len(ids):
            raise ValueError("学生记牌词表无效")
        tracker = OpponentTracker(vocabulary, *tracking_rules())
        self.clock = torch.as_tensor(tracker.clock, device=device)
        self.costs = torch.as_tensor(tracker.costs, device=device)
        self.horizons = torch.tensor(HORIZONS, device=device).view(1, -1, 1)
        self.index = torch.arange(CARDS, device=device)

    def __call__(self, probabilities, tick, state):
        upper, unseen, recent, revealed, cycling = state.long().split((1, 1, 4, 8, 4), 1)
        known = (revealed[..., None] == self.index).any(1)
        blocked = (cycling[..., None] == self.index).any(1)
        memory = torch.where(recent[..., None] > 0, (recent[..., None] == self.index).float(), probabilities[:, :4])
        eligible = ((unseen != 0) | known) & ~blocked & (self.index >= 2)
        now = tick.long()
        targets = self.clock[now] + (self.costs - upper).clamp_min(0)
        waits = (torch.searchsorted(self.clock, targets) - now).clamp_min(1)
        fraction = (self.horizons + 1 - waits[:, None]).clamp_min(0) / self.horizons
        available = fraction * eligible[:, None]
        forecast = probabilities[:, 4:]
        wait = forecast[:, :, :1] + (forecast[:, :, 1:] * (1 - available[:, :, 1:])).sum(2, keepdim=True)
        cards = forecast[:, :, 2:] * available[:, :, 2:]
        # 未亮牌仅改变普通牌的相对权重。全被屏蔽的窗口必须保留零质量。
        scale = torch.where((unseen > 0) & (unseen < 8) & ~known, unseen / 8, 1.0)
        adjusted = cards * scale[:, None, 2:]
        total = adjusted.sum(2, keepdim=True)
        adjusted = adjusted * (cards.sum(2, keepdim=True) / torch.where(total > 0, total, 1.0))
        return torch.cat((memory, torch.cat((wait, torch.zeros_like(wait), adjusted), 2)), 1)


class StudentBatch:
    def __init__(self, state, ids, device="cuda"):
        self.device = torch.device(device)
        self.policy = model.Policy.from_weights(state["weights"]).eval().to(device)
        self.weights = dict(self.policy.named_parameters())
        self.heads = reinforcement.restore(state).eval().to(device)
        self.core = ops()
        self.belief = PublicBelief(ids, self.device)

    @torch.inference_mode()
    def scores(self, rows, hidden):
        return torch.cat(self._score_parts(rows, hidden), 1)

    def _score_parts(self, rows, hidden):
        board, extra, mana, public, ages, legal, tracker = rows.split(FIELDS, dim=1)
        board = torch.cat((board, public), 1)
        elixir = mana / 100000.0
        logits = self.core.memory_policy(hidden, ages.long(), None, self.weights)[0]
        allowed = (legal[..., None] == self.belief.index).any(1) & (self.belief.index >= 2)
        logits = logits.masked_fill(~allowed, -torch.inf)
        heads = self.heads
        logits, dg, _, context = heads.tactics(
            board, elixir, hidden, logits, condition=lambda p: self.belief(p, board[:, :1], tracker)
        )
        gate = heads.gate(torch.cat((hidden, elixir), 1)).squeeze(1) + dg
        joint, _, z, _ = heads.forms(board, extra, context, gate, logits, dg)
        # 每次只传回两个局面向量及历史隐层，选定普通牌后才求对应格子的分数。
        return joint, z, torch.cat((context, hidden), 1)


def _placement(policy, scene, features, card, identity):
    tactical, history = features[:64], features[64:]
    hidden = skill_policy.placement_hidden(policy, scene, identity)
    grid = policy.grid(tactical, card, hidden=history)
    grid += skill_policy.placement_output(policy, hidden)
    return grid, hidden


def _four_slots(policy, answer, board, extra):
    # 与端上对照时仍核对四个槽位，包含未选牌和不可负担的牌。
    scene, features = answer[CARDS : CARDS + 64], answer[CARDS + 64 :]
    cards = board[2:6]
    hand = policy.w["forms.identity.weight"][cards + 124 * extra[:4]]
    grids = [_placement(policy, scene, features, c, e)[0].ravel() for c, e in zip(cards, hand, strict=True)]
    return np.concatenate((answer[: CARDS + 64], *grids))


def compare(expected, actual):
    if (
        expected.shape != actual.shape
        or expected.ndim != 2
        or expected.shape[1] != CHECK_WIDTH
        or not len(expected)
        or not np.array_equal(np.isneginf(expected), np.isneginf(actual))
        or not np.isfinite(actual[:, CARDS:]).all()
        or not np.isfinite(actual[:, 0]).all()
        or np.isposinf(actual).any()
        or np.isnan(actual).any()
    ):
        raise ValueError("学生输出形状、合法动作或有限性不符")
    # 深层门控的对数分数在低概率动作上对舍入较敏感，同时约束分数和最终概率。
    np.testing.assert_allclose(actual[:, :CARDS], expected[:, :CARDS], rtol=0.0, atol=5e-4)
    np.testing.assert_allclose(actual[:, CARDS:], expected[:, CARDS:], rtol=1e-5, atol=1e-4)

    def distribution(x):
        x = np.exp(x - x.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)

    error = np.abs(distribution(actual[:, :CARDS]) - distribution(expected[:, :CARDS])).max()
    if error > 5e-5:
        raise ValueError("联合动作概率偏差超限")
    diff = np.abs(np.where(np.isfinite(actual), actual, 0.0) - np.where(np.isfinite(expected), expected, 0.0))
    return {
        "rows": len(actual),
        "probability_max": float(error),
        "joint_max": float(diff[:, :CARDS].max()),
        "context_max": float(diff[:, CARDS : CARDS + 64].max()),
        "grid_max": float(diff[:, CARDS + 64 :].max()),
    }


class BatchedPolicy(TowerPolicy):
    """每拍只交出一次请求。无合法动作也刷新本局增量历史，不消耗随机数。"""

    def __init__(self, weights, *, check_history=False):
        self.events = []
        self.cpu_events = []
        self.boundary_checks = self.boundary_changes = 0
        self.check_history = check_history
        self.checked = []
        host = host_ops()
        if tuple(host.student_fields) != FIELDS or host.event_capacity != EVENTS:
            raise ValueError("学生的 C++ 输入布局与模型不符")
        self.pack_student = host.student_packet
        super().__init__(weights)

    def encode_event(self, fields):
        self.events.append(fields)
        if self.check_history or not self.checked:
            super().encode_event(fields)
        else:
            self.cpu_events.append(fields)

    def _cpu_scores(self):
        if self.cpu_result is None:
            for event in self.cpu_events:
                super().encode_event(event)
            self.cpu_events.clear()
            self.cpu_result = super().joint_scores(*self.current)
        return self.cpu_result

    def _choice(self, scores, reference_scores):
        # 同一组 Gumbel 噪声只生成一次。前两名差值接近浮点误差时，先核验再决定。
        noise = self.rng.gumbel(size=scores.shape)
        ranked = scores + noise
        chosen = int(ranked.argmax())
        best = ranked[chosen]
        ranked[chosen] = -np.inf
        if best - ranked.max() > 0.001:
            return chosen
        self.boundary_checks += 1
        precise = reference_scores()
        np.testing.assert_allclose(precise, scores, atol=5e-4, rtol=0.0)
        actual = int((precise + noise).argmax())
        self.boundary_changes += int(chosen != actual)
        return actual

    def sample_joint(self, scores, context):
        checks = self.boundary_checks
        card = self._choice(scores, lambda: self._cpu_scores()[0])
        if checks != self.boundary_checks:
            # 临界决策必须用实际裁决的分布与上下文计算梯度。
            scores, context, _ = self._cpu_scores()
        self.trace.append(self.last_frame, scores, card, context)
        return card

    def draw(self, scores):
        # 落点在学生视角下取样和求导。转换到世界坐标由端上代码统一完成。
        def cpu_grid():
            _, context, (tactical, hand) = self._cpu_scores()
            card, slot = self.selected
            grid, self.cell_hidden = _placement(self, context, np.concatenate((tactical, self.h)), card, hand[slot])
            self.cell_scores = self.placement_logits(grid, np.isfinite(scores))
            return self.cell_scores

        self.cell_scores = scores
        cell = self._choice(scores, cpu_grid)
        self.record_cell(self.cell_scores, cell, self.cell_hidden)
        return cell

    def native_action(self, observation, board, elixir_raw, *, training=False):
        self.sent = False
        action = super().native_action(observation, board, elixir_raw, training=training)
        if not self.sent:
            self.request()
        return action

    def request(self, fields=()):
        packet = self.pack_student(self.last_frame, self.events, fields)
        self.events.clear()
        self.sent = True
        return greenlet.getcurrent().parent.switch(packet)

    def joint_scores(self, board, extra, cards, mana):
        self.current = board, extra, cards, mana
        self.cpu_result = None
        # 第一批在采样前全量复核。另对固定世界保留独立的 CPU 历史，跨拍持续抽检。
        check = not self.checked or (self.check_history and self.last_frame % 50 == 0)
        if check:
            joint, context, parts = self._cpu_scores()
            grids = [
                super(BatchedPolicy, self).joint_grid(parts, context, c, i).ravel() for i, c in enumerate(board[2:6])
            ]
            expected = np.concatenate((joint, context, *grids))
        state = public_state(self.opponent, self.last_frame)
        answer = self.request((board, extra, mana, self.public_events, self.age[2], cards, state))
        if check:
            actual = _four_slots(self, answer, board, extra)
            self.checked.append(dict(compare(expected[None], actual[None]), tick=self.last_frame))
        return answer[:CARDS], answer[CARDS : CARDS + 64], answer[CARDS + 64 :]

    def joint_grid(self, parts, context, card, slot):
        self.selected = card, slot
        extra = self.current[1]
        identity = self.w["forms.identity.weight"][card + 124 * int(extra[slot])]
        grid, self.cell_hidden = _placement(self, context, parts, card, identity)
        if not np.isfinite(grid).all():
            raise ValueError("落点分数无效")
        return grid


class _Graph:
    """每种批宽独占静态输入和输出。图内无采样，不改动任何随机流。"""

    def __init__(self, function, *inputs):
        self.inputs = inputs
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            function(*inputs)
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.output = function(*inputs)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, *inputs):
        for target, source in zip(self.inputs, inputs, strict=True):
            target[: len(source)].copy_(torch.from_numpy(source), non_blocking=True)
        self.graph.replay()
        return self.output


class StudentInference(StudentBatch):
    """全局编号固定，存活子集缩小时只索引对应的记忆。"""

    @torch.inference_mode()
    def __init__(self, state, ids, width):
        super().__init__(state, ids)
        self.width = width
        # 增量图的空行只写专用尾槽，绝不重复写存活世界。
        self.chunk = 64
        self.storage = torch.zeros((5, 2, width + self.chunk, 3, 289, 64), device=self.device)
        self.hidden = torch.zeros((width + self.chunk, HIDDEN), device=self.device)
        self.lengths = np.zeros(width, dtype=np.int64)
        self.next_tick = np.full(width, FIRST)
        self.pad = np.arange(width, width + self.chunk, dtype=np.int64)
        dummy = torch.zeros((self.chunk, 15), dtype=torch.long, device=self.device)
        dummy[:, 0] = torch.as_tensor(self.pad, device=self.device)
        self.history = _Graph(self._append, dummy)
        self.graphs = {}

    def _append(self, events):
        from native_runner.training.replay252k.batch_actor import incremental

        slots, starts, take = (events[:, i].contiguous() for i in range(3))
        tokens = events[:, 3:].reshape(-1, 2, 6)
        states = incremental(self.policy, tokens, starts, self.storage, None, slots)
        self.hidden.index_copy_(0, slots, states[torch.arange(self.chunk, device=self.device), take])

    def _score(self, rows, ids):
        return _checked_scores(*self._score_parts(rows, self.hidden.index_select(0, ids)))

    def _run_scores(self, rows, ids):
        size = max(32, 1 << (len(rows) - 1).bit_length())
        if size not in self.graphs:
            self.graphs[size] = _Graph(
                self._score,
                torch.zeros((size, sum(FIELDS)), device=self.device),
                torch.zeros(size, dtype=torch.long, device=self.device),
            )
        packed = self.graphs[size](rows, ids)[: len(rows)].cpu().numpy()
        if packed[:, -1].any():
            raise ValueError("学生批量推理产生无效分数")
        return packed[:, :-1]

    @torch.inference_mode()
    def forward(self, indices, packets):
        ids = np.asarray(indices, dtype=np.int64)
        if (
            not len(ids)
            or packets.shape != (len(ids), INPUT)
            or len(set(indices)) != len(ids)
            or np.any((ids < 0) | (ids >= self.width))
            or not np.array_equal(self.next_tick[ids], packets[:, 0])
        ):
            raise ValueError("学生批次世界重复或拍号不连续")
        self.next_tick[ids] += STRIDE
        count = packets[:, 1].astype(np.int64)
        if np.any((count < 0) | (count > EVENTS) | (count + self.lengths[ids] > 288)):
            raise ValueError("增量历史超限")
        tokens = packets[:, 3 : 3 + 6 * EVENTS].reshape(-1, EVENTS, 6)
        for offset in range(0, int(count.max()), 2):
            pos = np.flatnonzero(count > offset)
            lanes = ids[pos]
            starts = self.lengths[lanes]
            added = np.minimum(2, count[pos] - offset)
            if not np.array_equal(tokens[pos, offset, 5], starts) or (
                offset + 1 < EVENTS
                and not np.array_equal(tokens[pos[added == 2], offset + 1, 5], starts[added == 2] + 1)
            ):
                raise ValueError("增量历史序号不连续")
            n = min(2, EVENTS - offset)
            for j in range(0, len(pos), self.chunk):
                part = slice(j, j + self.chunk)
                length = len(pos[part])
                block = np.zeros((self.chunk, 15), np.int64)
                block[:, 0] = self.pad
                block[:length, 0] = lanes[part]
                block[:length, 1] = starts[part]
                block[:length, 2] = added[part] - 1
                block[:length, 3 : 3 + 6 * n] = tokens[pos[part], offset : offset + n].reshape(length, -1)
                self.history(block)
            self.lengths[lanes] += added

        active = np.flatnonzero(packets[:, 2])
        if not len(active):
            return np.empty((0, OUTPUT), np.float32)
        return self._run_scores(packets[active, -sum(FIELDS) :], ids[active])
