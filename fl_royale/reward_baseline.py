"""按决策前的最低存活塔血差和原生拍号插值。每组只使用其他采集组的终局。"""

import numpy as np

from .reward_match import OPPONENTS
from .training import FIRST, LIMIT, REWARD, STRIDE

KNOTS = (-0.4, -0.12, 0.0, 0.12, 0.4)
FEATURES = 2 * len(KNOTS)
PRIOR_WINDOWS = 960 // STRIDE
BASELINE = {
    "method": "leave_worker_out_by_opponent_and_owner",
    "time_knots": [FIRST, LIMIT - 1],
    "hp_knots": list(KNOTS),
    "prior_windows": PRIOR_WINDOWS,
}


def _segments(row):
    """塔血变化拍起使用新血量。终局拍和停止决策后的变化不进入基线。"""
    end = min(LIMIT, row["terminal_tick"])
    audit = row["audit"]
    times, hp = zip(*audit["tower_hp"], strict=True)
    times = np.asarray(times)
    if (
        times.dtype.kind != "i"
        or times[0] != 0
        or end <= FIRST
        or times[-1] > row["terminal_tick"]
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("基线缺少有效的塔血时间线")
    n = times.searchsorted(end)
    maximum = np.asarray(audit["max_hp"], np.float64)
    health = np.asarray(hp[:n], np.float64)
    if (
        maximum.shape != (6,)
        or health.shape != (n, 6)
        or not np.isfinite(maximum).all()
        or not (maximum > 0).all()
        or not np.array_equal(health[0], maximum)
        or not ((0 <= health) & (health <= maximum)).all()
    ):
        raise ValueError("基线缺少完整六塔血量或上限")
    health = health.reshape(n, 2, 3)
    fallen = (health == 0).sum(2)
    weakest = np.where(health > 0, health, np.inf).min(2)
    weakest[~np.isfinite(weakest)] = 0
    scale = min(maximum[i] for i in (1, 2, 4, 5))
    own = row["student_owner"]
    enemy = 1 - own
    lead = fallen[:, enemy] - fallen[:, own]
    gap = (weakest[:, own] - weakest[:, enemy]) / scale
    # 掉塔差优先。同样掉塔时仍比较最低存活塔。超出两端的差距饱和，不外推。
    gap = np.where(lead, np.sign(lead), gap).clip(KNOTS[0], KNOTS[-1])
    knots = np.asarray(KNOTS)
    left = np.searchsorted(knots, gap, side="right").clip(1, len(knots) - 1) - 1
    weight = (gap - knots[left]) / (knots[left + 1] - knots[left])
    basis = np.zeros((n, len(knots)))
    basis[np.arange(n), left] = 1 - weight
    basis[np.arange(n), left + 1] = weight
    return times[:n], basis


def _interpolate(basis, ticks):
    time = ((ticks - FIRST) / (LIMIT - 1 - FIRST))[:, None]
    return np.concatenate((basis * (1 - time), basis * time), axis=1)


def decision_features(row, ticks):
    starts, basis = _segments(row)
    ticks = np.asarray(ticks)
    if (
        ticks.ndim != 1
        or ticks.dtype.kind != "i"
        or np.any((ticks < FIRST) | (ticks >= min(LIMIT, row["terminal_tick"])))
    ):
        raise ValueError("基线决策超出对局时间线")
    return _interpolate(basis[starts.searchsorted(ticks, side="right") - 1], ticks)


def fit_stratum(rows, span):
    """按整组留出拟合岭回归。用区间内拍号的一、二阶矩精确累计，避免展开数百万拍。"""
    if span < 1 or len(rows) % span or len(rows) <= span:
        raise ValueError("交叉估计需要至少两个完整的采集组")
    groups = len(rows) // span
    games = np.zeros((groups, 2), np.int64)
    scores = np.zeros_like(games)
    gram = np.zeros((groups, 2, FEATURES, FEATURES))
    rhs = np.zeros((groups, 2, FEATURES))
    windows = squares = 0
    for i, row in enumerate(rows):
        key = i // span, row["student_owner"]
        reward = REWARD[row["result"]]
        starts, basis = _segments(row)
        # 映射到首个可观察该次塔血变化的决策窗口。同窗多次变化只取最后一次。
        length = len(range(FIRST, min(LIMIT, row["terminal_tick"]), STRIDE))
        indices = np.maximum(0, (starts - FIRST + STRIDE - 1) // STRIDE)
        duration = np.diff(indices, append=length).astype(np.float64)
        center = _interpolate(basis, FIRST + STRIDE * (indices + (duration - 1) / 2))
        slope = np.concatenate((-basis, basis), axis=1) * STRIDE / (LIMIT - 1 - FIRST)
        spread = duration * (duration**2 - 1) / 12
        gram[key] += center.T @ (duration[:, None] * center) + slope.T @ (spread[:, None] * slope)
        rhs[key] += reward * (duration @ center)
        games[key] += 1
        scores[key] += reward
        windows += length
        squares += length * reward**2

    def other(a):
        # 分别累加前后组，避免大数相减时本组样本通过舍入影响自己的基线。
        result = np.zeros_like(a)
        result[1:] = a[:-1].cumsum(0)
        result[:-1] += a[:0:-1].cumsum(0)[::-1]
        return result

    if np.any(other(games) == 0):
        raise ValueError("基线缺少独立的同阵营对局")
    mean = (other(scores) / other(games))[..., None]
    system = other(gram) + PRIOR_WINDOWS * np.eye(FEATURES)
    target = other(rhs) + PRIOR_WINDOWS * mean
    # 每拍是至多四个端点的凸组合。约束端点即可保证所有预测都在胜负范围内。
    estimate = np.linalg.solve(system, target[..., None])[..., 0].clip(-1, 1)
    estimate = np.where(abs(mean) == 1, mean, estimate)

    def mse(prediction):
        prediction = np.broadcast_to(prediction, rhs.shape)
        residual = squares - 2 * (prediction * rhs).sum() + np.einsum("gsi,gsij,gsj->", prediction, gram, prediction)
        return float(max(0, residual / windows))

    return estimate, {"groups": groups, "windows": windows, "owner_mse": mse(mean), "state_mse": mse(estimate)}


def fit(rows, span):
    """各卡组在每个进程中的配额相同，按原顺序分层，保留整组留出边界。"""
    if span < 1 or len(rows) % span or len(rows) <= span:
        raise ValueError("交叉估计需要至少两个完整的采集组")
    groups = len(rows) // span
    strata = {}
    for row in rows:
        name = row["opponent"]
        if name not in OPPONENTS:
            raise ValueError("未知对手卡组")
        strata.setdefault(name, []).append(row)

    coefficients, diagnostics = {}, {}
    for name, games in strata.items():
        quota = len(games) // groups
        if not quota or any(
            sum(r["opponent"] == name for r in rows[i : i + span]) != quota for i in range(0, len(rows), span)
        ):
            raise ValueError("对手卡组在各采集组中的配额不一致")
        coefficients[name], diagnostics[name] = fit_stratum(games, quota)
    windows = sum(s["windows"] for s in diagnostics.values())
    summary = {"groups": groups, "windows": windows, "by_opponent": diagnostics}
    for key in ("owner_mse", "state_mse"):
        summary[key] = sum(s[key] * s["windows"] for s in diagnostics.values()) / windows
    return coefficients, summary
