"""FL Royale 师生奖励。终局胜负与逐拍塔血势差分开累计。"""

import hashlib
import math
import mmap

import numpy as np
import orjson

from .on_device.python.skill_policy import RESIDUALS, residual_shapes
from .on_device.python.spell_placement import SUPERVISION_WEIGHT
from .reward_audit import verify_placements
from .reward_baseline import BASELINE, FEATURES, decision_features, fit
from .reward_match import OPPONENTS
from .training import FIRST, LIMIT, REWARD, STRIDE, TrainingPolicy

BIAS = "forms.decision.bias"
WEIGHT = "forms.decision.weight"
PLACE_BIAS = "forms.place.2.bias"
PLACE_WEIGHT = "forms.place.2.weight"
PARAMETERS = (BIAS, WEIGHT, PLACE_BIAS, PLACE_WEIGHT)
DECISION_SHAPE = (127, 65)
PLACE_SHAPE = (576, 97)
SPLIT = 127 * 65
SIZE = SPLIT + 576 * 97
EXTRA_SHAPES = {k: v for name in RESIDUALS for k, v in residual_shapes(name).items()}
EXTRA_SLICES = {}
EXPANDED_SIZE = SIZE
for _key, _shape in EXTRA_SHAPES.items():
    EXTRA_SLICES[_key] = slice(EXPANDED_SIZE, EXPANDED_SIZE + math.prod(_shape))
    EXPANDED_SIZE += math.prod(_shape)
EXTRA_SPLIT = EXTRA_SLICES["forms.place_residual.0.weight"].start
EXPANDED_PARAMETERS = (*PARAMETERS, *EXTRA_SHAPES)
EXPANDED_RECIPE = "fl16-mobile-residual-joint-pg.v15"
LEGACY_EXPANDED_RECIPE = "fl16-mobile-residual-joint-pg.v11"
PREVIOUS_EXPANDED_RECIPE = "fl16-mobile-residual-joint-pg.v13"
STEP = 0.06


def residual_gradients(planes, name, params, contexts, scores, weights):
    """用同一次采样的对数概率导数反传两层，保留基线各插值项和塔血项。"""
    first, bias, last = residual_shapes(name)
    x = np.asarray(contexts, dtype=np.float64)
    pre = x @ params[first].astype(np.float64).T + params[bias]
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(pre, -60, 60)))
    hidden = pre * sigmoid
    inner = (scores @ params[last].astype(np.float64)) * (sigmoid + hidden * (1.0 - sigmoid))
    for plane, scale in zip(planes, weights.T, strict=True):
        weighted = inner * scale[:, None]
        plane[EXTRA_SLICES[first]] = (weighted.T @ x).ravel()
        plane[EXTRA_SLICES[bias]] = weighted.sum(0)
        plane[EXTRA_SLICES[last]] = (scores.T @ (hidden * scale[:, None])).ravel()


# 胜负通道不折扣。塔血通道的资格迹按原生拍衰减，等待与无合法动作期间同样计时。
RECIPE = "fl16-mobile-stratified-joint-pg.v14"
BETA = 0.1
TRACE_TICKS = 120
SHAPING = {
    "beta": BETA,
    "gamma": 1.0,
    "terminal_potential": "observed",
    "trace_ticks": TRACE_TICKS,
    "baseline": BASELINE,
}


def tower_deltas(row):
    """塔血势差记在变化前一拍，含原生终局拍的实际变化。"""
    end = row["terminal_tick"]
    audit = row["audit"]
    maximum = np.asarray(audit["max_hp"], dtype=np.float64)
    ticks, health = zip(*audit["tower_hp"], strict=True)
    ticks = np.asarray(ticks, dtype=np.int64)
    fraction = np.asarray(health, dtype=np.float64) / maximum
    if (
        ticks[0] != 0
        or ticks[-1] > end
        or end <= FIRST
        or np.any(np.diff(ticks) <= 0)
        or not np.all(fraction[0] == 1.0)
        or not np.isfinite(fraction).all()
    ):
        raise ValueError("塔血势函数轨迹不完整")
    potential = (fraction[:, :3].sum(1) - fraction[:, 3:].sum(1)) / 3.0
    if row["student_owner"] == 1:
        potential *= -1
    delta = BETA * np.diff(potential)
    changed = delta != 0
    return (
        ticks[1:][changed] - 1,
        delta[changed],
        {"changes": int(changed.sum()), "total": float(delta.sum()), "absolute": float(np.abs(delta).sum())},
    )


def tower_returns(row, decisions):
    """只在势差变化处递推，并按原生拍距取回各决策的局中反馈。"""
    ticks, delta, stats = tower_deltas(row)
    end = row["terminal_tick"]
    if np.any((decisions < FIRST) | (decisions >= end)):
        raise ValueError("局面决策时间线与塔血轨迹不一致")
    decay = np.exp(-np.diff(ticks) / TRACE_TICKS)
    for i in range(len(decay) - 1, -1, -1):
        delta[i] += decay[i] * delta[i + 1]
    following = ticks.searchsorted(decisions)
    valid = following < len(ticks)
    indices = following[valid]
    credit = np.zeros(len(decisions), dtype=np.float64)
    credit[valid] = np.exp((decisions[valid] - ticks[indices]) / TRACE_TICKS) * delta[indices]
    return credit, stats


class TowerPolicy(TrainingPolicy):
    """按决策拍保存联合动作。普通牌另存合法格上的条件分布及实际落点头输入。"""

    def __init__(self, weights):
        from .reward_host import ops

        super().__init__(weights)
        for key, bias, shape in ((WEIGHT, BIAS, DECISION_SHAPE), (PLACE_WEIGHT, PLACE_BIAS, PLACE_SHAPE)):
            rows, width = shape
            if self.w[key].shape != (rows, width - 1) or self.w[bias].shape != (rows,):
                raise ValueError("学生决策头或落点头形状不符")
        self.trace = ops().DecisionTrace(len(range(FIRST, LIMIT, STRIDE)))
        self.placements = []
        self.spell_targets = {}

    @property
    def decisions(self):
        return len(self.trace)

    def record_cell(self, scores, cell, hidden):
        if (
            scores.shape != (576,)
            or not 0 <= cell < 576
            or not np.isfinite(scores[cell])
            or np.isnan(scores).any()
            or np.isposinf(scores).any()
            or hidden.shape != (96,)
            or not np.isfinite(hidden).all()
        ):
            raise ValueError("落点或落点隐层无效")
        # scores 已应用本拍合法格掩码，非法格的概率与梯度皆为零。
        prob = scores.astype(np.float64)
        np.exp(prob - prob.max(), out=prob)
        prob /= -prob.sum()
        if self.spell_quality is not None:
            quality = self.spell_quality
            if not np.array_equal(quality > 0, np.isfinite(scores)):
                raise ValueError("法术覆盖格与采样掩码不一致")
            target = np.square(quality, dtype=np.float64)
            target /= target.sum()
            self.spell_targets[self.last_frame] = (
                target + prob, float(quality[cell]), float(quality.max()), int(np.count_nonzero(quality)),
            )
        prob[cell] += 1.0
        self.placements.append((self.last_frame, cell, prob, hidden.copy()))

    def finish(self, row, *, evaluate=False):
        actions = self.trace.actions()
        ticks, chosen = actions.T
        if not len(ticks) or len(ticks) != row["decisions"] or ticks[-1] >= LIMIT or np.any((ticks - FIRST) % STRIDE):
            raise ValueError("局面决策时间线与塔血轨迹不一致")
        credit, row["shaping"] = tower_returns(row, ticks)
        side = row["audit"]["sides"][row["student_owner"]]
        normal = np.flatnonzero(chosen >= 2)
        queued = sorted(side["queued"])
        if (
            len(normal) != len(self.placements)
            or len(normal) != len(queued)
            or any(
                ticks[i] != tick or tick != point[0] or self.cards.get(card) != chosen[i]
                for i, (tick, _, card), point in zip(normal, queued, self.placements, strict=True)
            )
        ):
            raise ValueError("普通牌决策、落点和原生入队回执不符")
        # 只让已按请求拍、执行拍和牌号核销的普通牌进入两项梯度。
        # 终局后才到期的排队命令保留审计，既不学习选牌也不学习落点。
        include = np.ones(len(ticks), bool)
        include[normal] = [due <= row["terminal_tick"] for _, due, _ in queued]
        casts = np.flatnonzero(chosen == 1)
        if sorted(ticks[casts].tolist()) != sorted(t for t, _ in side["ability_requests"]):
            raise ValueError("技能采样与请求拍不符")
        confirmed = {requested for requested, *_ in side["ability_executed"]}
        include[casts] = [tick in confirmed for tick in ticks[casts]]
        executed = normal[include[normal]]
        if not len(executed) or len(executed) != len(side["plays"]):
            raise ValueError("缺少已执行的落点监督")
        selected = [p for p, kept in zip(self.placements, include[normal], strict=True) if kept]
        row["trained_decisions"] = int(include.sum())
        row["placement_decisions"] = len(executed)
        row["sampled_cells"] = [[tick, cell] for tick, cell, _, _ in selected]
        spell_rows = [i for i, (tick, *_) in enumerate(selected) if tick in self.spell_targets]
        row["spell_placement"] = [
            [selected[i][0], *self.spell_targets[selected[i][0]][1:]] for i in spell_rows
        ]
        verify_placements(row)
        if evaluate:
            return
        _, _, gradients, contexts = zip(*selected, strict=True)
        score = np.asarray(gradients)
        x = np.column_stack((contexts, np.ones(len(selected))))
        # 基线特征每行和为一，统计量相加即为未加权的胜负梯度。
        features = decision_features(row, ticks)
        used = np.flatnonzero(features[include].any(0))
        weights = np.column_stack((features[:, used], credit))
        weights[~include] = 0
        planes = np.empty((len(used) + 1, EXPANDED_SIZE if self.expanded else SIZE), np.float64)
        planes[:, :SPLIT] = self.trace.reduce(weights).reshape(len(planes), -1)
        grid = planes[:, SPLIT:SIZE].reshape(-1, *PLACE_SHAPE)
        for matrix, column in zip(grid, weights[executed].T, strict=True):
            matrix[:] = score.T @ (column[:, None] * x)
        if self.expanded:
            scenes, derivatives = self.trace.derivatives()
            residual_gradients(planes, "decision_residual", self.w, scenes, derivatives, weights)
            residual_gradients(planes, "place_residual", self.w, contexts, score, weights[executed])
        if spell_rows:
            auxiliary = np.asarray([self.spell_targets[selected[i][0]][0] for i in spell_rows])
            grid[-1] += SUPERVISION_WEIGHT * (auxiliary.T @ x[spell_rows])
            if self.expanded:
                residual_gradients(
                    planes[-1:], "place_residual", self.w, np.asarray(contexts)[spell_rows],
                    auxiliary, np.full((len(spell_rows), 1), SUPERVISION_WEIGHT),
                )
        return used, planes


class GradientBatch:
    """进程独占共享分区。终局回报和插值基线在全批证据核验后相减。"""

    def __init__(self, workers, span, *, expanded=False):
        def shared(shape, dtype):
            return np.ndarray(shape, dtype, buffer=mmap.mmap(-1, int(np.prod(shape)) * np.dtype(dtype).itemsize))

        self.span = span
        self.expanded = expanded
        self.size = EXPANDED_SIZE if expanded else SIZE
        # 前面的行累计各插值端点的对数概率梯度，末两行分别为胜负和塔血加权梯度。
        self.sums = {name: shared((workers, 2, FEATURES + 2, self.size), np.float64) for name in OPPONENTS}
        self.receipts = shared((workers * span, 32), np.uint8)

    @staticmethod
    def receipt(row):
        # 绑定整条记录。只核对计数无法发现同样决策数下塔血拍号、技能或落点被替换。
        data = orjson.dumps(row, option=orjson.OPT_SORT_KEYS)
        return np.frombuffer(hashlib.sha256(data).digest(), np.uint8)

    def add(self, index, row, used, planes):
        if (
            not 0 <= index < len(self.receipts)
            or self.receipts[index].any()
            or used.ndim != 1
            or not len(used)
            or used.dtype.kind != "i"
            or used[0] < 0
            or used[-1] >= FEATURES
            or np.any(np.diff(used) <= 0)
            or planes.shape != (len(used) + 1, self.size)
            or not np.isfinite(planes).all()
        ):
            raise ValueError("重复或无效的奖励梯度")
        receipt = self.receipt(row)
        owner, reward = row["student_owner"], REWARD[row["result"]]
        sums = self.sums[row["opponent"]][index // self.span, owner]
        for group, grad in zip(used, planes[:-1], strict=True):
            sums[group] += grad
            if reward == 1:
                sums[-2] += grad
            elif reward == -1:
                sums[-2] -= grad
        sums[-1] += planes[-1]
        self.receipts[index] = receipt

    def update(self, rows):
        if not np.array_equal(self.receipts, [self.receipt(row) for row in rows]):
            raise ValueError("奖励梯度与已核验对局不一致")
        baseline, diagnostics = fit(rows, self.span)
        terminal, shaped = np.zeros((2, self.size), np.float64)
        # 卡组只在赛后划分回报，绝不注入策略输入。保持计划中的对局权重。
        for name, coefficients in baseline.items():
            for owner in (0, 1):
                results = {r["result"] for r in rows if r["student_owner"] == owner and r["opponent"] == name}
                sums = self.sums[name][:, owner]
                # 同卡组同阵营全胜、全平或全负时，消去恒定的胜负项，保留逐拍塔血梯度。
                if len(results) > 1:
                    terminal += sums[:, -2].sum(0)
                    terminal -= np.einsum("wb,wbd->d", coefficients[:, owner], sums[:, :FEATURES])
                shaped += sums[:, -1].sum(0)
        terminal /= len(rows)
        shaped /= len(rows)
        combined = terminal + shaped
        norm = float(np.linalg.norm(combined))
        if not np.isfinite(norm):
            raise ValueError("奖励梯度范数无效")
        stats = {
            "baseline": diagnostics,
            "terminal_norm": float(np.linalg.norm(terminal)),
            "shaping_norm": float(np.linalg.norm(shaped)),
            "decision_norm": math.hypot(np.linalg.norm(combined[:SPLIT]), np.linalg.norm(combined[SIZE:EXTRA_SPLIT])),
            "placement_norm": math.hypot(np.linalg.norm(combined[SPLIT:SIZE]), np.linalg.norm(combined[EXTRA_SPLIT:])),
            "gradient_norm": norm,
        }
        # 共享一次全局范数裁剪，新增落点分支不扩大总步长。
        delta = (STEP * combined / max(1.0, norm)).astype(np.float32)
        joint = delta[:SPLIT].reshape(DECISION_SHAPE)
        place = delta[SPLIT:SIZE].reshape(PLACE_SHAPE)
        changes = {BIAS: joint[:, -1], WEIGHT: joint[:, :-1], PLACE_BIAS: place[:, -1], PLACE_WEIGHT: place[:, :-1]}
        if self.expanded:
            for key, shape in EXTRA_SHAPES.items():
                changes[key] = delta[EXTRA_SLICES[key]].reshape(shape)
        return changes, stats
