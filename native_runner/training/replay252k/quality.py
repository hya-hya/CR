"""回放学习率、后训练约束与同局验证。"""

import hashlib
import math

import numpy as np

SCHEDULE = dict(version=1, warmup_fraction=.1, warmup_limit=180, minimum=.08,
                scratch_temporal=dict(warmup_fraction=.25, warmup_limit=180, minimum=.30))
POST = dict(version=1, awr_weight=.3, anchor_weight=.25, anchor="parent_to_student_own_card_cell")


def lr_factor(step, total, *, scratch_temporal=False):
    """预热和余弦衰减分开，单轮也能到达设定峰值。"""
    if not 1 <= step <= total:
        raise ValueError("回放更新步越界")
    schedule = SCHEDULE["scratch_temporal"] if scratch_temporal else SCHEDULE
    warmup = min(schedule["warmup_limit"], max(1, round(total * schedule["warmup_fraction"])))
    if step <= warmup:
        return step / warmup
    phase = (step - warmup) / (total - warmup)
    floor = schedule["minimum"]
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * phase))


def anchor_report(stats):
    plays, cards, cells = stats.tolist()
    if not (plays > 0 and plays.is_integer() and all(math.isfinite(v) and v >= -1e-6 * plays
                                                    for v in (cards, cells))):
        raise ValueError("后训练缺少有效出牌或父策略偏移异常")
    return dict(plays=int(plays), card_kl=max(0., cards / plays), cell_kl=max(0., cells / plays))


def comparison(parent, candidate, scenarios, parent_counts, candidate_counts):
    """同局的所有缺失场景一起抽样，避免将同一回放当作多份独立证据。"""
    if (parent_counts.shape != candidate_counts.shape or parent_counts.ndim != 2
            or parent_counts.shape[1] != 1 + len(scenarios)
            or not np.array_equal(parent_counts[:, 0], candidate_counts[:, 0])):
        raise ValueError("验证配对局次或出牌数不符")
    plays = parent_counts[:, 0]
    for metrics, counts in ((parent, parent_counts), (candidate, candidate_counts)):
        if (counts.dtype != np.int64 or plays.sum() <= 0 or (counts < 0).any()
                or (counts[:, 1:] > plays[:, None]).any()
                or any(metrics[k]["plays"] != plays.sum() or
                       metrics[k]["joint"] != counts[:, i].sum() / plays.sum()
                       for i, k in enumerate(scenarios, 1))):
            raise ValueError("验证逐局联合命中与场景统计不符")
    delta = (candidate_counts[:, 1:] - parent_counts[:, 1:]).sum(1)
    plays = plays * len(scenarios)
    rng = np.random.default_rng(71)
    samples = []
    for _ in range(40):
        index = rng.integers(len(plays), size=(50, len(plays)))
        totals = plays[index].sum(1)
        if (totals == 0).any():
            raise ValueError("验证重采样缺少出牌")
        samples.extend(delta[index].sum(1) / totals)
    low, high = np.quantile(samples, [.025, .975]).tolist()
    return dict(games=len(plays), joint_delta=float(delta.sum() / plays.sum()), paired_95=[low, high],
                scenarios={k: candidate[k]["joint"] - parent[k]["joint"] for k in scenarios},
                verdict="improved" if low > 0 else "regressed" if high < 0 else "inconclusive")


def evidence(out, row, parent_counts, candidate_counts, scenarios):
    """独立保存父子模型同局验证计数。离线断点和完整轮次分开记账。"""
    info = row["post_training"]
    path = _path(out, row)
    info["comparison"] = comparison(info["parent_dev"], row["dev"], scenarios, parent_counts, candidate_counts)
    if path.exists():
        # 终局验证后、写入训练日志前中断时，复核已有计数，不覆盖旧证据。
        with np.load(path, allow_pickle=False) as data:
            if (not np.array_equal(data["parent"], parent_counts)
                    or not np.array_equal(data["candidate"], candidate_counts)):
                raise ValueError("恢复后的逐局验证结果发生变化")
    else:
        tmp = path.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, parent=parent_counts, candidate=candidate_counts)
        tmp.replace(path)
    info["evidence"] = _proof(out, path)


def _path(out, row):
    return out / ("pending-post.npz" if row.get("complete") is False else f"post-{row['epoch']}.npz")


def _proof(out, path):
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                dev_sha256=hashlib.sha256((out / "dev.txt").read_bytes()).hexdigest())


def verify(out, row, state, scenarios):
    from .hog26 import verify_strategy
    from . import tactics

    recipe = row.get("train_recipe", {})
    verify_strategy(state, recipe)
    tactics.verify(state, row)
    if "lr_schedule" in state or "lr_schedule" in recipe:
        if (state.get("lr_schedule") != SCHEDULE or recipe.get("lr_schedule") != SCHEDULE
                or state.get("placement_memory") != recipe.get("placement_memory")):
            raise ValueError("学习率调度或落点记忆记录不符")
    if "post_train" not in state and "post_train" not in recipe and "post_training" not in row:
        return
    info = row.get("post_training", {})
    anchor = info.get("anchor", {})
    if (state.get("post_train") != POST or recipe.get("post_train") != POST
            or recipe.get("lr_schedule") != SCHEDULE or recipe.get("hog26_only")
            or not state.get("parent_sha256") or info.get("parent_sha256") != state["parent_sha256"]
            or type(anchor.get("plays")) is not int or anchor["plays"] <= 0
            or not all(math.isfinite(anchor.get(k, math.nan)) and anchor[k] >= 0 for k in ("card_kl", "cell_kl"))):
        raise ValueError("后训练配方、父模型或约束统计不符")
    path = _path(out, row)
    if not path.is_file() or info.get("evidence") != _proof(out, path):
        raise ValueError("后训练同局验证证据不符")
    with np.load(path, allow_pickle=False) as data:
        parent, candidate = data["parent"], data["candidate"]
    if (len(parent) != len((out / "dev.txt").read_text().splitlines())
            or info["comparison"] != comparison(info["parent_dev"], row["dev"], scenarios, parent, candidate)):
        raise ValueError("后训练验证比较与逐局记录不一致")
