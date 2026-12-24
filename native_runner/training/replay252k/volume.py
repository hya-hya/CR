"""按本轮训练分区的真实大小分配局次。只有具备有效标签的行才可入账。"""

import gzip
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from . import hog26
from .training_core import ops

ARENA_GAMES = 1024
LEGACY_ARENA_GAMES = 500
LEGACY_EVAL_GAMES = 500
EVAL_GAMES = 2048
TASKS = ("elixir", "memory", "forecast_1", "forecast_3", "forecast_6", "spell", "first", "offline", "mask")
REPLAY_RECIPE = dict(version=1, order="paired_mobile", allocation="uncovered_first",
                     max_games=512, max_events=24576, mask_denominator="at_least_primary_own_plays",
                     specialist_supplements="scale_by_unique_fraction", critic="separate_terminal",
                     critic_lr=0.0003, critic_resume_lr=0.0001, confidence_lr=0.00045,
                     confidence_resume_lr=0.00005, confidence_scale=0.10)


def training_batches(ids, n, rng):
    """按近似局长装批。长局的余数与相邻长度合批，最后两个短批均分，不改变验证集顺序。"""
    if not len(ids):
        return []
    order = rng.permutation(ids)
    lengths = n[order].astype(np.int64)
    if lengths.min() < 0 or lengths.max() >= 288:
        raise ValueError("训练回放长度越界")
    widths = (lengths // 16 + 1) * 16
    permutation = np.argsort(-widths, kind="stable")
    order, widths = order[permutation], widths[permutation]
    batches = []
    start = 0
    while start < len(order):
        length = int(widths[start])
        size = min(REPLAY_RECIPE["max_games"], REPLAY_RECIPE["max_events"] // length)
        remaining = len(order) - start
        if size < remaining < 2 * size:
            size = (remaining + 1) // 2
        batches.append((order[start:start + size], length))
        start += size
    rng.shuffle(batches)
    return batches


def maskable(history, target):
    return ops().replay_maskable(history, target)


def enforce_mask(history, masked, target, selected, generator):
    """只保留入选局的遮蔽，随机补遮至少一个能影响后续监督的己方坐标。"""
    draws = torch.rand(history.shape[:2], device=history.device, generator=generator)
    return ops().enforce_mask(history, masked, target, selected, draws)


@torch.no_grad()
def eligible(batch, mobile, opponent, spells):
    mana, recent, future = opponent.targets(batch)
    target = batch[:, 1:]
    card = target[..., 0].long()
    valid = (card >= 2) & (target[..., 2] > 0)
    ordinary = valid.any(1)
    spell = (valid & (target[..., 1] == 2) & spells[card]).any(1)
    mask = maskable(batch[:, :-1], target).any(1) & mobile
    return torch.stack(((mana >= 0).any(1), (recent >= 0).any((1, 2)), *(future >= 0).any(1).unbind(1),
                        spell, ordinary, ordinary, mask), 1)


def allocate(valid, main, ids):
    """优先专精视角，再选全卡组仍未覆盖的有效回放。"""
    general, post = ids[:main], ids[main:]
    if (len(ids) != len(valid) or not len(post) or len(np.unique(post)) != len(post)
            or len(np.unique(general)) != main or (main and not np.isin(post, general).all())):
        raise ValueError("训练计划存在重复或分区错误")
    chosen = valid.copy()
    for j in range(len(TASKS)):
        chosen[:main, j] &= ~np.isin(general, post[valid[main:, j]])
    return chosen


def supplements(pool, need, n, rng):
    """分轮无放回抽样，仅补足有缺口的任务。"""
    size = int(need.max())
    if (size and not len(pool)) or need.min() < 0:
        raise ValueError("辅助任务有效局次不足")
    if not size:
        return [], []
    ids = np.concatenate([rng.permutation(pool) for _ in range((size + len(pool) - 1) // len(pool))])[:size]
    groups = training_batches(np.arange(size), n[ids], rng)
    return ([(ids[pos], length) for pos, length in groups],
            [pos[:, None] < need for pos, _ in groups])


def supplement_counts(possible, chosen, need, rng):
    """每列独立补齐。先选该任务从未覆盖的回放，证据不足才无放回轮换已有回放。"""
    if possible.shape != chosen.shape or need.shape != (chosen.shape[1],) or (need < 0).any():
        raise ValueError("补充任务的可用证据与配额不符")
    counts = (possible & ~chosen).astype(np.int64)
    for j, missing in enumerate(need - counts.sum(0)):
        if missing < 0:
            raise ValueError("未覆盖回放多于任务缺口")
        if not missing:
            continue
        pool = np.flatnonzero(possible[:, j])
        if not len(pool):
            raise ValueError(f"辅助任务 {TASKS[j]} 无可用补充证据")
        # 同一任务尽量不重复补同一局。不同任务优先复用已安排的移动端视角。
        available = pool[counts[pool, j] == 0]
        take = min(missing, len(available))
        if take:
            order = rng.permutation(available)
            used = counts[order].any(1)
            selected = np.concatenate((order[used], order[~used]))[:take]
            counts[selected, j] += 1
        cycles, rest = divmod(missing - take, len(pool))
        counts[pool, j] += cycles
        if rest:
            counts[rng.permutation(pool)[:rest], j] += 1
    return counts


def paired_supplements(plan, possible, chosen, need, rng):
    """把补充视角放回来源局所在的批次，交给同一次优化器更新。"""
    counts = supplement_counts(possible, chosen, need, rng)
    repetitions = counts.max(1)
    indices = np.repeat(np.arange(len(counts)), repetitions)
    position = np.arange(len(indices)) - np.repeat(repetitions.cumsum() - repetitions, repetitions)
    selected = counts[indices] > position[:, None]
    ends = np.cumsum([len(group) for group, _ in plan])
    cuts = np.searchsorted(indices, ends[:-1])
    offsets = np.r_[0, ends[:-1]]
    extra = [(group[rows - start], length)
             for (group, length), rows, start in zip(plan, np.split(indices, cuts), offsets, strict=True)]
    return extra, np.split(selected, cuts)


def coverage(train, plan, extra, post, masks):
    """按 train.txt 的行序累计每项监督的使用次数。多次使用同一回放只算一场独立样本。"""
    ids = np.concatenate([group for group, _ in plan + extra + post])
    selected = torch.cat(masks).cpu().numpy()
    if selected.shape != (len(ids), len(TASKS)) or selected.dtype != np.bool_:
        raise ValueError("任务选择与训练回放未对齐")
    if len(np.unique(train)) != len(train) or not np.isin(ids, train).all() or train.min() < 0:
        raise ValueError("任务覆盖清单重复或含训练分区外回放")
    index = np.empty(int(train.max()) + 1, np.int64)
    index[train] = np.arange(len(train))
    rows = index[ids]
    return np.stack([np.bincount(rows[mask], minlength=len(train)) for mask in selected.T], 1).astype(np.uint32)


def distinct_games(counts, target):
    if (counts.shape != (target, len(TASKS)) or counts.dtype != np.uint32
            or not (counts.sum(0) == target).all()):
        raise ValueError("逐局监督次数与任务配额不符")
    return dict(zip(TASKS, np.count_nonzero(counts, axis=0).tolist(), strict=True))


def coverage_record(out, epoch, counts, *, resume):
    """保存独立的逐局计数。原地恢复只读已有记录，复算后逐项比较。"""
    path = out / f"coverage-{epoch}.npz"
    if resume:
        with np.load(path, allow_pickle=False) as previous:
            if not np.array_equal(previous["counts"], counts):
                raise ValueError("断点与本轮逐局监督次数不符")
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, counts=counts)
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                train_sha256=hashlib.sha256((out / "train.txt").read_bytes()).hexdigest())


def verify_coverage(out, row, target, *, specialist):
    recipe = row["train_recipe"].get("replay")
    if recipe is None and "task_unique_games" not in row and "task_coverage" not in row:
        return
    proof = row.get("task_coverage", {})
    path = out / f"coverage-{row['epoch']}.npz"
    tags = (out / "train.txt").read_bytes()
    if (recipe != REPLAY_RECIPE or proof.get("file") != path.name or not path.is_file()
            or proof.get("train_sha256") != hashlib.sha256(tags).hexdigest()
            or proof.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("回放更新配方、分区或逐局监督摘要不符")
    with np.load(path, allow_pickle=False) as data:
        counts = data["counts"]
    distinct = distinct_games(counts, target)
    rows = tags.splitlines()
    if (len(rows) != target or len(set(rows)) != target or row.get("task_unique_games") != distinct
            or any(type(v) is not int for v in row["task_unique_games"].values())):
        raise ValueError("独立回放覆盖数与逐局记录不符")
    if specialist:
        pool = set((out / "hog26_train.txt").read_bytes().splitlines())
        chosen = np.array([tag in pool for tag in rows])
        if (not pool or chosen.sum() != len(pool) or counts[~chosen].any()
                or counts[chosen].min() < target // len(pool)
                or counts[chosen].max() > (target + len(pool) - 1) // len(pool)):
            raise ValueError("仅专精监督超出胜局范围或未均匀轮换")


@dataclass(frozen=True)
class ReplayStep:
    """索引指向全卡组、补充、专精三组视角按顺序拼接的清单。"""

    index: int
    mobile: bool
    specialist: bool = False
    auxiliary: bool = False
    paired: int | None = None


def optimizer_steps(plan, extra, post, modes):
    if len(modes) != len(plan) or (plan and len(extra) != len(plan)):
        raise ValueError("主批次与补充视角未对齐")
    steps = []
    if plan:
        for i, (mobile, (rows, length)) in enumerate(zip(modes, extra, strict=True)):
            if length != plan[i][1] or not np.isin(rows, plan[i][0]).all():
                raise ValueError("补充视角与主批次的回放或长度不符")
            steps.append(ReplayStep(i, bool(mobile), paired=len(plan) + i if len(rows) else None))
    else:
        # 仅专精模式复用有全部标签的胜局补足回放配额，不重复专精主损失。
        steps.extend(ReplayStep(i, True, auxiliary=True) for i in range(len(extra)))
    steps.extend(ReplayStep(len(plan) + len(extra) + i, True, specialist=True) for i in range(len(post)))
    return steps


class Journal:
    """逐局写入压缩日志，检查点只保留摘要和统计。"""

    def __init__(self, path):
        self.path = path
        self.count = 0
        self.sha = hashlib.sha256()

    def __enter__(self):
        self.resources = ExitStack()
        self.open_member()
        return self

    def open_member(self):
        self.resources.close()
        self.stream = self.resources.enter_context(gzip.open(self.path, "ab" if self.count else "xb", compresslevel=3))

    def __exit__(self, *exc):
        self.resources.close()

    def append(self, game):
        raw = (json.dumps(game, separators=(",", ":"), allow_nan=False) + "\n").encode()
        self.stream.write(raw)
        self.sha.update(raw)
        self.count += 1

    def report(self):
        return dict(file=self.path.name, count=self.count, sha256=self.sha.hexdigest())


def read(out, report, name):
    if report["file"] != name:
        raise ValueError("逐局日志路径不符")
    sha = hashlib.sha256()
    count = 0
    with gzip.open(out / name, "rb") as stream:
        for raw in stream:
            sha.update(raw)
            count += 1
            yield json.loads(raw)
    if count != report["count"] or sha.hexdigest() != report["sha256"]:
        raise ValueError("逐局记录数量或摘要不符")


def evaluation_target(report):
    """新报告绑定评估配额、并发宽度和实际批次，旧报告只按原始场数复核。"""
    if "evaluation" not in report:
        target = LEGACY_EVAL_GAMES
    else:
        target = EVAL_GAMES
        if (report["evaluation"] != EVALUATION or report.get("width") != ARENA_GAMES):
            raise ValueError("独立评估配额或并发批次不符")
    if type(report.get("matches")) is not int or report["matches"] != target:
        raise ValueError("独立评估场数不符")
    return target


EVALUATION = dict(version=2, games=EVAL_GAMES, batches=[ARENA_GAMES, ARENA_GAMES])


def arena_target(recipe, replay_games):
    """只有历史记录未单列博弈配额，按当时的回放场数复核。"""
    config = recipe.get("parallel_arena") or {}
    if not isinstance(config, dict):
        raise ValueError("并行博弈配方不符")
    if config.get("version") in (2, 3) or recipe.get("version") == 6:
        expected = ARENA_GAMES
    elif "arena_games" not in recipe:
        return replay_games
    else:
        expected = LEGACY_ARENA_GAMES
    if type(recipe.get("arena_games")) is not int or recipe["arena_games"] != expected:
        raise ValueError(f"每轮 PPO 和交叉博弈必须各完成 {expected} 局")
    return expected


def validate(row, target):
    recipe = row["train_recipe"]
    games = arena_target(recipe, target)
    general = 0 if recipe["hog26_only"] else target
    post = target
    if row["hog26"].get("recipe") in (hog26.ROUND_RECIPE, hog26.ROUND_VARIANT_RECIPE):
        post = row["hog26"].get("unique_games", 0)
        if not 0 < post <= target or recipe.get("hog26_games") != post or "arena_games" not in recipe:
            raise ValueError("速猪专精配额与样本量不符")
    expected = general + post
    if (recipe["round_games"] != target or row["hog26"]["games"] != post
            or row["train_history_mix"]["general_games"] != general
            or row["train_history_mix"]["games"] != expected or row["train_mask"]["games"] != target
            or row["task_games"] != dict.fromkeys(TASKS, target)
            or row["reinforcement"]["matches"] != games or row["duels"]["matches"] != games):
        raise ValueError("回放监督或原生博弈场数与配额不符")
    return games


def prepare(plan, post, modes, tables, sides, rotate, swap_rng, opponent, spells, rng, target, n):
    """先核查每局可用监督，固定交换方向供训练复用。"""
    from .train import rotate_matches

    swaps, evidence, mobile_evidence = [], [], []
    device = tables[0].device
    for k, (ids, length) in enumerate(plan + post):
        specialist = k >= len(plan)
        mobile = specialist or bool(modes[k])
        if specialist:
            swap = torch.as_tensor(sides[ids] == 1, device=device)
        elif rotate:
            swap = torch.rand(len(ids), device=device, generator=swap_rng) < .5
        else:
            swap = torch.zeros(len(ids), dtype=torch.bool, device=device)
        index = torch.as_tensor(ids, device=device)
        batch = tables[int(mobile)][index, :length + 1]
        evidence.append(eligible(rotate_matches(batch, swap), mobile, opponent, spells))
        if not specialist:
            if mobile:
                mobile_evidence.append(evidence[-1])
            else:
                view = rotate_matches(tables[1][index, :length + 1], swap)
                mobile_evidence.append(eligible(view, True, opponent, spells))
        swaps.append(swap)
    ids = np.concatenate([group for group, _ in plan + post])
    main = sum(len(group) for group, _ in plan)
    if main not in (0, target):
        raise ValueError("全卡组训练计划不完整")
    chosen = allocate(torch.cat(evidence).cpu().numpy(), main, ids)
    need = target - chosen.sum(0)
    if main:
        possible = torch.cat(mobile_evidence).cpu().numpy()
        possible[np.isin(ids[:main], ids[main:])] = False
        extra, masks = paired_supplements(plan, possible, chosen[:main], need, rng)
        swapped = torch.zeros(len(n), dtype=torch.bool, device=device)
        swapped[torch.as_tensor(ids[:main], device=device)] = torch.cat(swaps[:len(plan)])
        extra_swaps = [swapped[torch.as_tensor(group, device=device)] for group, _ in extra]
    else:
        extra, masks = supplements(ids, need, n, rng)
        extra_swaps = [torch.as_tensor(sides[group] == 1, device=device) for group, _ in extra]
    split = list(torch.as_tensor(chosen, device=device).split([len(s) for s in swaps]))
    extra_masks = [torch.as_tensor(mask, device=device) for mask in masks]
    return (extra, swaps[:len(plan)] + extra_swaps + swaps[len(plan):],
            split[:len(plan)] + extra_masks + split[len(plan):])


def specialist_pool(ids, sides, table, opponent, spells):
    """筛出移动端所有任务均具备证据的回放。"""
    from .train import rotate_matches

    if not len(ids):
        return ids
    keep = []
    for start in range(0, len(ids), 256):
        group = ids[start:start + 256]
        swap = torch.as_tensor(sides[group] == 1, device=table.device)
        batch = rotate_matches(table[torch.as_tensor(group, device=table.device)], swap)
        keep.append(eligible(batch, True, opponent, spells).all(1))
    return ids[torch.cat(keep).cpu().numpy()]
