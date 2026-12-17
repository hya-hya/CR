"""全卡组事件模型。固定测试局，默认按四种移动端历史下的平均联合命中率选模。"""

import argparse
import fcntl
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import arena_runtime, boundary, duel, hog26, ladder, reinforcement as rl, round_games, spells, volume
from .fresh_holdout import scratch_partition
from . import quality, training_core
from .mode_balance import load_modes
from .tail_balance import first_play_counts, tail_weights
from .model import PlacementMemory, Policy, RotationContext, confidence_head, cuts
from .opponent import HORIZONS, LEGACY_RECIPE, V2_RECIPE, RECIPE, RECIPES, OpponentTasks, report as opponent_report

DATA_SHA = "135295ab15795e0cd5bbbba1147eb6e0a07f64229e8c2e2e28717712b7bda541"
BENCHMARK_HASHES = {
    "c769432ce0407082b70bb56e879895ce610ecab60f253a7dd604b9727305df93",
    "6bb9e0a9ccfedef2d12ec139bb3ed34ebb8243ae3f7dc10293b514c7b3738c7b",
    "0fc2af9c05fa8b861a1368cce906bf40a7522ab533d0f275f52586f3c02cd3ae",
    "3c503cf2df367519cf37302cb6c45f0f812a09704d4108b6d7c477fd0ab8b520",
    "ad2b9124e01c5b389afb02cf5242ecd87d75b794062b8e80ffdc6995c301d007",
    "fe7233a309252a103e2226e7c9eeb68232ba7e3e1a76fb4e1382661a960138c4",
    "6c9742931e9ecda5c5bf43aa355a586e448ac42a5092890c6dd018af3c935bc3",
    "0b06438d7e0cf57313984cd0663074e26fe5b70a936b47a0f7ad2749fe41a364",
    "7878bfdd7c38cec20ed3317edd4a70e8c9a287f6a561b7b3c422628e851e9232",
    "3245f505d85f222bac9705ce67ec2444c02a98d84e65e107cc9110c016774da8",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(n):
    # 复用初版的 5000 局作为测试集，另取验证集。空局没有选牌监督。
    order = np.random.default_rng(71).permutation(len(n))
    test, rest = np.split(order, [5000])
    dev, train = np.split(rest[n[rest] > 0], [5000])
    return train, dev, test


def verify_histories(z, n, partitions, *, rotate_sides=False):
    """核对事件覆盖，并拒绝不同集合之间完全相同的非空对局。"""
    if n.min() < 0 or n.max() >= 288 or n.sum() != len(z):
        raise ValueError("事件数有误或超过模型位置上限")
    starts = n.cumsum() - n
    previous = set()
    for split_index, indices in enumerate(partitions):
        current = set()
        for i in indices:
            rows = z[starts[i] : starts[i] + n[i]]
            # 移动端可见序列相同也算重复，即使原始技能或对手坐标不同。
            visible = rows[rows[:, 0] >= 2]
            if not len(visible):
                continue
            if rotate_sides:
                rotated = visible.copy()
                rotated[:, 1] = 3 - rotated[:, 1]
                rotated[:, 2] = np.where(
                    (rotated[:, 1] == 2) & (rotated[:, 2] > 0), 577 - rotated[:, 2], 0
                )
                rotated_key = hashlib.sha256(rotated).digest()
                if rotated_key in previous:
                    raise ValueError("不同数据集存在重复的旋转移动端对局")
                current.add(rotated_key)
            visible[visible[:, 1] == 1, 2] = 0
            key = hashlib.sha256(visible).digest()
            if key in previous:
                raise ValueError("不同数据集存在重复的移动端对局")
            current.add(key)
        previous.update(current)


def verify_partitions(run, tags, partitions):
    for name, indices in zip(("train", "dev", "test"), partitions, strict=True):
        recorded = np.loadtxt(run / (name + ".txt"), dtype=str, ndmin=1)
        if not np.array_equal(recorded, tags[indices]):
            raise ValueError(f"{run} 的 {name} 对局编号或顺序发生变化")


def load_checkpoint(run, cards, *, verify_report=True):
    path = run / "best.pt"
    sha = digest(path)
    if verify_report and sha != json.loads((run / "test.json").read_text())["best"]["sha256"]:
        raise ValueError("权重与测试报告不符")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["data_sha256"] != DATA_SHA or state["cards"] != cards:
        raise ValueError("训练数据或卡牌词表不匹配")
    return state, sha


def pack(z, n, mobile, device, *, max_events=None):
    """移除不可见事件后重算位置与间隔，保留真实落点供监督。"""
    match = np.repeat(np.arange(len(n)), n)
    if mobile:
        keep = z[:, 0] != 1
        match, z = match[keep], z[keep]
    lengths = np.bincount(match, minlength=len(n))
    pos = np.arange(len(z)) - (lengths.cumsum() - lengths)[match] + 1
    gap = np.diff(z[:, 3], prepend=0)
    gap[pos == 1] = z[pos == 1, 3]
    rows = np.column_stack((z[:, :3], z[:, 3] // 20, np.searchsorted(cuts, gap), pos, z[:, 3]))
    width = int(n.max()) if max_events is None else max_events
    table = torch.zeros((len(n), width + 2, 7), dtype=torch.int32, device=device)
    table[torch.as_tensor(match, device=device), torch.as_tensor(pos, device=device)] = torch.as_tensor(
        rows, dtype=torch.int32, device=device
    )
    return table


def subset_tables(z, n, ids, device):
    """只装入所需对局，保留原局顺序和全数据集填充宽度。"""
    mask = np.zeros(len(n), dtype=bool)
    mask[ids] = True
    rows = z[np.repeat(mask, n)]
    local = np.searchsorted(np.flatnonzero(mask), ids)
    tables = [pack(rows, n[mask], mode, device, max_events=int(n.max())) for mode in (False, True)]
    return tables, local, n[mask]


def rotate_matches(batch, swap):
    """交换整局双方，按 18×32 格旋转。隐藏坐标、填充和时间字段不变。"""
    return training_core.ops().rotate_batch(batch, swap)


def inputs(batch, mobile):
    return training_core.ops().history_input(batch, mobile)


def mask_own_cells(history, probability, generator):
    """只抹去移动端己方普通牌的历史坐标。概率可按局广播。"""
    missing = torch.rand(history.shape[:2], device=history.device, generator=generator) < probability
    return training_core.ops().apply_mask(history, missing)


def corrupt_mobile_history(history, fraction, generator):
    """保留部分完整对局，其余每局独立抽取缺失率，覆盖零星缺失和持续缺失。"""
    draws = torch.rand((len(history), 2), device=history.device, generator=generator)
    rates = draws[:, :1] * (draws[:, 1:] < fraction)
    return mask_own_cells(history, rates, generator)


MOBILE_SCENARIOS = {"mobile": 0., "mobile_quarter": .25, "mobile_missing": .5, "mobile_all_missing": 1.}


def scenario_history(history, generator):
    """逐局随机分配四种缺失率，批内各场景局数相差至多一局。"""
    rates = torch.tensor(list(MOBILE_SCENARIOS.values()), device=history.device)
    size = len(history)
    order = torch.randperm(size, device=history.device, generator=generator)
    offset = torch.randint(len(rates), (1,), device=history.device, generator=generator)
    return mask_own_cells(history, rates[(order + offset) % len(rates)][:, None], generator)


def mobile_joint(metrics):
    plays = metrics["mobile"]["plays"]
    for name in MOBILE_SCENARIOS:
        row = metrics.get(name, {})
        if not (row.get("plays") == plays > 0 and 0 <= row.get("joint", math.nan) <= 1
                and all(math.isfinite(row.get(k, math.nan)) for k in ("card_nll", "cell_nll"))):
            raise ValueError(f"移动端场景验证异常 {name}")
    return sum(metrics[name]["joint"] for name in MOBILE_SCENARIOS) / len(MOBILE_SCENARIOS)


MASK_VERSION = 1
DEFAULT_MASKED_GAMES = 0.30
MASK_VALIDATION_RATE = 0.5


def mask_schedule(peak, progress):
    """前期覆盖较多缺失场景，后期逐步恢复完整历史，始终保留遮蔽。"""
    if not 0 < peak <= 1 or not 0 <= progress <= 1:
        raise ValueError("遮蔽比例或训练进度无效")
    return peak * (1 + 5 * (1 - progress) ** 2) / 6


def masked_counts(history, masked, target):
    """只计入能影响后续己方落点预测的历史。当前位置已属于下一事件的输入。"""
    visible = volume.maskable(history, target)
    hidden = visible & (masked[..., 2] == 0)
    return torch.stack((visible.sum(), hidden.sum(), hidden.any(1).sum()))


def replay_view(tables, ids, length, swap, selected, mobile, balanced, rate, generator, totals):
    """生成一组训练输入。原始标签在历史遮蔽前保留，不将完整视角的敌方坐标带到移动端。"""
    table = tables[int(mobile)]
    batch = rotate_matches(table[torch.as_tensor(ids, device=table.device), :length + 1], swap)
    history = inputs(batch, mobile)
    if mobile:
        target = batch[:, 1:]
        masked = (scenario_history(history, generator) if balanced
                  else corrupt_mobile_history(history, rate, generator))
        masked = volume.enforce_mask(history, masked, target, selected[:, 8], generator)
        totals += masked_counts(history, masked, target)
        history = masked
    return batch, history


def validate_mask_record(record):
    recipe = record.get("train_recipe", {})
    stats = record.get("train_mask", {})
    dev = record["dev"].get("mobile_missing", {})
    if not (
        recipe.get("mask_version") == MASK_VERSION and 0 < recipe.get("masked_games", 0) <= 1
        and 0 < stats.get("games", 0) <= record["train_history_mix"]["mobile_games"]
        and stats["games"] <= stats.get("hidden", 0) < stats.get("eligible", 0)
        and stats.get("validation_rate") == MASK_VALIDATION_RATE
        and dev.get("plays") == record["dev"]["mobile"]["plays"] > 0
        and all(math.isfinite(dev.get(k, math.nan)) for k in ("card_nll", "cell_nll"))
        and 0 <= dev.get("joint", math.nan) <= 1
    ):
        raise ValueError(f"第 {record['epoch']} 轮落点遮蔽训练或验证缺失、异常")


def batches(ids, n, rng):
    plan = []
    for length in range(16, 289, 16):
        group = ids[(n[ids] >= length - 16) & (n[ids] < length)]
        group = rng.permutation(group)
        size = min(512, 24576 // length)
        plan.extend((group[i : i + size], length) for i in range(0, len(group), size))
    rng.shuffle(plan)
    return plan


def history_modes(rng, length, mobile_fraction):
    """固定抽样次数， A/B 两组共享批次顺序和随机数。"""
    if not 0 <= mobile_fraction <= 1:
        raise ValueError("移动端历史采样比例须在 0 到 1 之间")
    return rng.random(length) < mobile_fraction


def mobile_schedule(first, last, progress):
    if not 0 <= progress <= 1:
        raise ValueError("课程进度不在有效范围")
    return first + (last - first) * progress


@torch.no_grad()
def update_ema(shadow, model, decay):
    source = list(model.parameters())
    target = list(shadow.parameters())
    if len(source) != len(target):
        raise ValueError("EMA 模型结构不一致")
    for a, b in zip(target, source, strict=True):
        a.lerp_(b.detach(), 1.0 - decay)
    for a, b in zip(shadow.buffers(), model.buffers(), strict=True):
        a.copy_(b)


def spatial_marginal_loss(logits, cell):
    """落点 1…576 按 32 行 × 18 列排列；非出牌位置不计分。"""
    return training_core.ops().spatial_loss(logits, cell)


def objective(pred, target, game_weight=None, actor_weight=1.0):
    return training_core.ops().replay_loss(pred, target, game_weight, actor_weight)


def discovery_loss(logits, target, ages, rarity_weight=None):
    """只在首次出牌时额外学习区分尚未出现的普通牌。"""
    return training_core.ops().discovery_loss(logits, target, ages, rarity_weight)


@torch.inference_mode()
def evaluate(model, tables, ids, n, *, per_game=None, opponent=None, by_group=None, rare_card_mask=None, by_rarity=None, by_geometry=None, missing_rate=0.0, mobile_only=False, spell_table=None, by_spell=None):
    model.eval()
    if opponent is not None:
        opponent.eval()
    result = {}
    if not 0 <= missing_rate <= 1:
        raise ValueError("落点缺失率须在 [0,1]")
    for mobile, table in enumerate(tables):
        if mobile_only and not mobile:
            continue
        if mobile and missing_rate:
            mask_rng = torch.Generator(device=table.device).manual_seed(20261216)
        spell_stats = torch.zeros(9, dtype=torch.long, device=table.device)
        stats = torch.zeros(6, dtype=torch.float64, device=table.device)
        aux_stats = torch.zeros((2, 3), dtype=torch.float64, device=table.device)
        width = 20 if opponent is not None and opponent.refinement is not None else 14
        aux_metrics = torch.zeros(width, dtype=torch.float64, device=table.device)
        by_seen = torch.zeros((2, 4), dtype=torch.long, device=table.device)
        for indices, length in batches(ids, n, np.random.default_rng(0)):
            batch = table[torch.as_tensor(indices, device=table.device), : length + 1]
            card, side, cell, *_ = batch[:, 1:].long().unbind(-1)
            history = inputs(batch, mobile)
            if mobile and missing_rate:
                history = mask_own_cells(history, missing_rate, mask_rng)
            hidden = model.encode(history)
            (_, logits, _, grid), ages, enemy_ages = model.predict_encoded(hidden, history, side, card)
            if opponent is not None:
                totals, metrics = opponent(hidden, batch, model, enemy_ages=enemy_ages)
                aux_stats += totals
                aux_metrics += metrics
            mask = (side == 2) & (cell > 0)
            predicted = logits.argmax(-1)
            hit = predicted == card
            guess = grid.argmax(-1)
            exact = guess == cell - 1
            if spell_table is not None:
                rows = spells.spell_counts(card, mask, predicted, cell, guess, spell_table)
                spell_stats += rows.sum(0)
                if mobile and by_spell is not None:
                    by_spell[indices] = rows.cpu().numpy()
            if mobile and by_geometry is not None:
                truth = (cell - 1).clamp_min(0)
                row_error = (guess // 18 - truth // 18).abs()
                col_error = (guess % 18 - truth % 18).abs()
                geo = (mask, mask & (row_error == 0), mask & (col_error == 0),
                       mask & (row_error + col_error <= 1))
                by_geometry[indices] = torch.stack([m.sum(1) for m in geo], 1).cpu().numpy()
            stats[0] += mask.sum()
            for i, (scores, label) in enumerate(((logits, card), (grid, cell - 1)), 1):
                stats[i] += F.cross_entropy(
                    scores.flatten(0, 1), label.masked_fill(~mask, -100).flatten(), reduction="sum"
                )
            outcomes = (mask, mask & hit, mask & exact, mask & hit & exact)
            counts = torch.stack([m.sum(1) for m in outcomes], 1)
            seen = ages.gather(-1, card.unsqueeze(-1)).squeeze(-1) > 0
            for group, select in enumerate((~seen, seen)):
                grouped = torch.stack([(m & select).sum(1) for m in outcomes], 1)
                by_seen[group] += grouped.sum(0)
                if mobile and by_group is not None:
                    by_group[indices, group] = grouped.cpu().numpy()
            if mobile and by_rarity is not None:
                rare = rare_card_mask[card]
                for group, select in enumerate((~seen & rare, ~seen & ~rare)):
                    grouped = torch.stack([(m & select).sum(1) for m in outcomes], 1)
                    by_rarity[indices, group] = grouped.cpu().numpy()
            stats[3:] += counts[:, 1:].sum(0)
            if mobile and per_game is not None:
                per_game[indices] = counts.cpu().numpy()
        count, *values = stats.tolist()
        mode = "mobile" if mobile else "complete"
        result[mode] = dict(
            plays=int(count),
            **dict(zip(("card_nll", "cell_nll", "card", "cell", "joint"), [v / count for v in values])),
        )
        if spell_table is not None:
            result[mode]["spells"] = spells.report(spell_stats)
        if opponent is not None:
            result[mode]["opponent"] = opponent_report(aux_stats, aux_metrics)
        for name, (plays, *hits) in zip(("first", "repeat"), by_seen.tolist()):
            if plays:
                result[mode][name] = {"plays": plays, **dict(zip(("card", "cell", "joint"), [v / plays for v in hits]))}
    return result


def evaluate_scenarios(model, tables, ids, n, *, opponent, spell_table, scenarios, per_game=None, joint_counts=None):
    """共用完整历史与标准移动端验证，按配方补齐缺失场景。"""
    counts = per_game
    if joint_counts is not None:
        if scenarios != MOBILE_SCENARIOS or joint_counts.shape != (len(ids), 1 + len(scenarios)):
            raise ValueError("后训练验证需要四种移动端场景和逐局计数")
        if counts is None:
            counts = np.empty((len(n), 4), dtype=np.int64)
    metrics = evaluate(model, tables, ids, n, opponent=opponent, spell_table=spell_table, per_game=counts)
    masked = None
    if joint_counts is not None:
        joint_counts[:, 0] = counts[ids, 0]
        masked = np.empty_like(counts) if per_game is not None else counts
        joint_counts[:, 1] = counts[ids, 3]
        scenarios = MOBILE_SCENARIOS
    for i, (name, rate) in enumerate(scenarios.items(), 1):
        if rate:
            metrics[name] = evaluate(
                model, tables, ids, n, spell_table=spell_table, opponent=opponent,
                missing_rate=rate, mobile_only=True, per_game=masked,
            )["mobile"]
            if joint_counts is not None:
                if not np.array_equal(joint_counts[:, 0], masked[ids, 0]):
                    raise ValueError("遮蔽改变了验证出牌数")
                joint_counts[:, i] = masked[ids, 3]
    return metrics


def evaluate_hog26(model, tables, ids, n, sides):
    """独立抽取本分区胜方视角，与训练使用相同的坐标归一化。"""
    selected = hog26.select(ids, sides)
    swap = torch.as_tensor(sides[selected] == 1, device=tables[0].device)
    subset = [rotate_matches(t[torch.as_tensor(selected, device=t.device)], swap) for t in tables]
    metrics = evaluate_scenarios(model, subset, np.arange(len(selected)), n[selected],
                                 opponent=None, spell_table=None, scenarios=MOBILE_SCENARIOS)
    return {"games": len(selected), "metrics": metrics, "mobile_joint": mobile_joint(metrics)}


def validate_opponent_record(record):
    groups = [record["train_opponent"], record["dev"]["mobile"]["opponent"], record["dev"]["complete"]["opponent"]]
    if "train_mask" in record:
        groups.append(record["dev"].get("mobile_missing", {}).get("opponent", {}))
    if "scenarios" in record.get("train_recipe", {}):
        groups.extend(record["dev"][name].get("opponent", {}) for name in MOBILE_SCENARIOS
                      if name not in ("mobile", "mobile_missing"))
    for i, group in enumerate(groups):
        for key in ("elixir_upper", "recent_four", "forecast"):
            task = group.get(key, {})
            if (type(task.get("labels")) is not int or task["labels"] <= 0
                    or not math.isfinite(task.get("loss", math.nan)) or task["loss"] < 0):
                raise ValueError(f"第 {record['epoch']} 轮对手监督缺失或异常，任务 {key}")
        if "replay" not in record.get("train_recipe", {}):
            continue
        if i and not (0 <= group["elixir_upper"].get("mae", math.nan) <= 10
                      and 0 <= group["recent_four"].get("accuracy", math.nan) <= 1):
            raise ValueError("圣水或记牌验证指标无效")
        forecast = group["forecast"]
        total = 0
        for ticks in HORIZONS:
            name = f"{ticks // 20}s"
            window = forecast.get(name, {})
            count = window.get("labels")
            if type(count) is not int or count <= 0:
                raise ValueError(f"预判窗口 {name} 有效标签缺失")
            if i:
                scores = ("accuracy", "play_accuracy", "timing_brier", "conditional_card_accuracy")
                if (type(window.get("plays")) is not int or not 0 < window["plays"] <= count
                        or any(not isinstance(window.get(k), (int, float)) or not 0 <= window[k] <= 1 for k in scores)):
                    raise ValueError(f"预判窗口 {name} 验证指标无效")
            total += count
        if total != forecast["labels"]:
            raise ValueError("预判分窗口与汇总标签数不符")


def opponent_tasks(cards, state=None, *, training=False):
    recipe = state.get("opponent_recipe") if state is not None else None
    tasks = OpponentTasks(cards, legacy=recipe == LEGACY_RECIPE, temporal=recipe != V2_RECIPE)
    if state is not None and (
        "opponent" in state or "opponent_recipe" in state or "train_opponent" in state.get("metrics", {})
    ):
        if recipe not in RECIPES or "opponent" not in state:
            raise ValueError("对手监督配方不一致")
        tasks.load_state_dict(state["opponent"])
        if not all(torch.isfinite(p).all() for p in tasks.parameters()):
            raise ValueError("对手监督参数异常")
    if training:
        tasks.upgrade()
    return tasks


def selection_key(row):
    scenarios = row.get("train_recipe", {}).get("scenarios")
    if scenarios is None and "mobile_joint" not in row:
        return 0., row["score"]
    if scenarios != MOBILE_SCENARIOS or row.get("mobile_joint") != mobile_joint(row["dev"]):
        raise ValueError("移动端场景与联合命中率记录不一致")
    if row.get("hog26", {}).get("recipe") in (hog26.VARIANT_RECIPE, hog26.LEGACY_ROUND_VARIANT_RECIPE, hog26.ROUND_VARIANT_RECIPE):
        return -row["hog26"]["mobile_joint"], row["score"]
    return -row["mobile_joint"], row["score"]


def verify_selection(out):
    selection = json.loads((out / "selection.json").read_text())
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    if [row["epoch"] for row in rows] != list(range(1, selection["epochs"] + 1)) or not rows:
        raise ValueError("验证轮次不完整")
    scores = [row["dev"]["mobile"]["card_nll"] + row["dev"]["mobile"]["cell_nll"] for row in rows]
    if scores != [row["score"] for row in rows]:
        raise ValueError("验证指标与记录分数不一致")
    average = selection.get("average")
    source_score = average["child_score"] if average else selection["score"]
    best = min(rows, key=selection_key)
    if any(("mobile_joint" in row) != ("mobile_joint" in best) for row in rows):
        raise ValueError("选轮规则不一致")
    if "mobile_joint" in best and any("train_mask" not in row or "train_opponent" not in row
                                      or "train_spells" not in row for row in rows):
        raise ValueError("移动端训练监督记录不完整")
    if not average and selection.get("mobile_joint") != best.get("mobile_joint"):
        raise ValueError("移动端选轮结果不匹配")
    if not all(map(math.isfinite, scores)) or source_score != best["score"]:
        raise ValueError("验证最优分数不匹配")
    if digest(out / "best.pt") != selection["sha256"]:
        raise ValueError("权重与验证记录不符")
    state = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    for row in rows:
        quality.verify(out, row, state, MOBILE_SCENARIOS)
        if "champion_training" in state or "champion_training" in row.get("train_recipe", {}):
            from . import champion
            if (state.get("champion_training") != champion.evidence(out)
                    or state["champion_training"] != row["train_recipe"].get("champion_training")):
                raise ValueError("终极冠军训练日志与权重不符")
    aligned = "round_games" in state or any("round_games" in r.get("train_recipe", {}) for r in rows)
    if aligned:
        with (out / "train.txt").open() as f:
            target = sum(1 for _ in f)
        if (target <= 0 or state.get("round_games") != target
                or state.get("duel_recipe") not in (duel.LEGACY_RECIPE, duel.RECIPE, rl.RECIPE)):
            raise ValueError("整轮场数或配方不符")
        with (out / "hog26_train.txt").open() as f:
            hog_tags = f.read().splitlines()
        unique_hog = len(set(hog_tags))
        if state.get("hog26_recipe") in (hog26.ROUND_RECIPE, hog26.ROUND_VARIANT_RECIPE):
            if (len(hog_tags) != unique_hog or state.get("hog26_games") != unique_hog
                    or not set(hog_tags).issubset((out / "train.txt").read_text().splitlines())):
                raise ValueError("速猪专精配额或分区不符")
        if not 0 < unique_hog <= target or any(r["hog26"]["unique_games"] != unique_hog for r in rows):
            raise ValueError("速猪训练样本数不符")
        decks = duel.pool(state["cards"])
        arena_games = volume.arena_target(state, target)
        if "replay_recipe" in state or "offline_critic" in state:
            rl.offline_critic(state)
            with torch.random.fork_rng(devices=[]):
                policy = Policy.from_weights(state["weights"])
                if ("lr_schedule" in state and state.get("placement_memory") != (policy.placement is not None)):
                    raise ValueError("落点记忆与训练配方不符")
                if (policy.confidence is None or not all(torch.isfinite(p).all() for p in policy.parameters())
                        or state.get("opponent_recipe") != RECIPE or state.get("spell_recipe") != spells.RECIPE):
                    raise ValueError("训练策略参数、落点置信度或监督配方不符")
                opponent_tasks(state["cards"], state)
        for row in rows:
            if state.get("replay_recipe") != row["train_recipe"].get("replay"):
                raise ValueError("权重与日志的回放更新配方不一致")
            if (state.get("rl_recipe") != row["reinforcement"]["recipe"]
                    or state["duel_recipe"] != row["duels"]["recipe"]):
                raise ValueError("权重与训练日志的博弈配方不一致")
            if state.get("parallel_arena") != row["train_recipe"].get("parallel_arena"):
                raise ValueError("权重与训练日志的并行博弈配方不一致")
            if volume.arena_target(row["train_recipe"], target) != arena_games:
                raise ValueError("权重与训练日志的原生博弈配额不一致")
            if "arena" in row["train_recipe"]:
                arena_runtime.verify_record(json.loads((out / "arena-runtime.json").read_text()),
                                            row["train_recipe"]["arena"], row["reinforcement"]["runtime"])
            if (row["train_recipe"].get("ladder") != state.get("ladder")
                    or row["train_recipe"].get("general_sha256") != state.get("general_sha256")):
                raise ValueError("天梯卡组来源或冻结对手摘要不一致")
            round_games.validate(out, row, decks, target, cards=state["cards"])
    if "rl_recipe" in state or "rl_heads" in state or any(
            "reinforcement" in row or "ppo_matches" in row.get("train_recipe", {}) for row in rows):
        if "rl_heads" not in state:
            raise ValueError("缺少强化学习参数")
        rl.restore(state)
        if not aligned:
            for row in rows:
                rl.validate(row)
                if row["train_recipe"].get("ppo_matches") != row["reinforcement"]["matches"]:
                    raise ValueError("PPO 对局数与训练配方不符")
        if len({row["reinforcement"]["runtime"] for row in rows}) != 1:
            raise ValueError("训练期间自博弈环境变化")
    if not aligned and ("duel_recipe" in state or any(
            "duels" in r or "duel_decks" in r.get("train_recipe", {}) for r in rows)):
        if state.get("duel_recipe") not in (duel.LEGACY_RECIPE, duel.RECIPE):
            raise ValueError("双模型对战配方不符")
        decks = duel.pool(state["cards"])
        for row in rows:
            recipe = row["train_recipe"]
            duel.validate(row.get("duels", {}), row["reinforcement"]["runtime"], recipe.get("duel_decks", 0),
                          decks, fresh=recipe.get("fresh_holdout") is not None)
    if "hog26_recipe" in state or any("hog26" in row for row in rows):
        if any(row.get("hog26", {}).get("recipe") != state.get("hog26_recipe") for row in rows):
            raise ValueError("速猪后训练配方不符")
        for row in rows:
            hog26.validate(row, mobile_joint)
    if "opponent" in state or any("train_opponent" in row for row in rows):
        if state.get("opponent_recipe") not in RECIPES or "opponent" not in state:
            raise ValueError("验证记录与对手监督权重不符")
        for row in rows:
            validate_opponent_record(row)
    if "spell_recipe" in state or any("train_spells" in row for row in rows):
        if state.get("spell_recipe") not in (spells.LEGACY_RECIPE, spells.V2_RECIPE, spells.V3_RECIPE, spells.RECIPE):
            raise ValueError("法术监督配方不匹配")
        for row in rows:
            spells.validate_record(row)
    if "mask_version" in state or any("train_mask" in row for row in rows):
        if state.get("mask_version") != MASK_VERSION:
            raise ValueError("落点遮蔽配方不匹配")
        for row in rows:
            validate_mask_record(row)
    if average:
        metrics = state["metrics"]
        dev = metrics["dev"]["mobile"]
        score = dev["card_nll"] + dev["cell_nll"]
        if not (
            metrics.get("average") == average and average["fraction"] == 0.5
            and average["parent"] == state["parent_sha256"] and metrics["epoch"] == best["epoch"]
            and score == selection["score"] == metrics["score"] and math.isfinite(score)
            and score < min(average["parent_score"], source_score) and state["epochs"] == len(rows)
        ):
            raise ValueError("平均权重的来源或验证分数不匹配")
    elif state["metrics"] != best or state["epochs"] != len(rows):
        raise ValueError("权重并非验证最优轮次")


def main():
    with ExitStack() as stack:
        _train(stack)


def fresh_policy(*, placement_memory):
    """把新分支的随机初始化与后续对手监督、价值头及采样隔离。"""
    model = Policy()
    if placement_memory:
        with torch.random.fork_rng(devices=[]):
            model.placement = PlacementMemory()
    return model


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", choices=("intl", "fl16-offline"), default="intl",
                        help="国际服原生训练或独立 16.635.1 离线实验（32 局并发）")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--benchmark", type=Path, help="上一版在固定测试集的逐局计数文件")
    parser.add_argument("--refine-from", type=Path, help="从同一划分的本仓卡组模型继续低学习率训练")
    parser.add_argument("--duel-ranking", type=Path, help="本仓固定验证集复算排名，默认取缓存旁的 duel-ranking.json")
    parser.add_argument("--rl-replays", type=Path, default=Path("/data/IL_Replay/replays"),
                        help="固定对局终局奖励的原始回放目录")
    parser.add_argument("--hog26-variants", type=Path, help="仅扩充专精训练分区，按原版速猪验证选轮")
    parser.add_argument("--hog26-only", action="store_true", help="只从已有权重进行速猪后训练")
    parser.add_argument("--hog26-tactics", action="store_true", help="在已校准的速猪模型上学习实时局势并逐批衰减人工初值")
    parser.add_argument("--hog26-ladder", action="store_true", help="速猪对随机终极冠军卡组，同策略与冻结对手两阶段 PPO")
    parser.add_argument("--frozen-hog", type=Path, help="纯神经专精，固定与旧最强速猪同卡组换边")
    parser.add_argument("--clean-hog", type=Path, help="首次迁移时恢复人工校准前的投影层")
    parser.add_argument("--champion-wins", type=Path, help="用直接父模型交叉训练的原生胜局补训局势网络")
    parser.add_argument("--champion-replays", type=Path, help="纯神经速猪补训终极冠军胜局与出牌时机")
    parser.add_argument("--neural-warm", type=Path, help="原生胜局训练的全新神经动作头")
    parser.add_argument("--pace-search", action="store_true", help="天梯换边组内进行反向扰动，按速猪胜负学习出牌时机")
    parser.add_argument("--post-train", action="store_true",
                        help="从 --refine-from 的已测试模型强化全卡组，增加优势加权与父策略约束")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数，默认 1")
    parser.add_argument("--mobile-fraction", type=float, default=0.6,
                        help="移动端可见历史的批次比例；对照默认 0.6")
    masking = parser.add_mutually_exclusive_group()
    masking.add_argument("--mobile-robust", action="store_true",
                         help="实验性四种坐标缺失率均衡采样")
    masking.add_argument("--masked-games", type=float, default=DEFAULT_MASKED_GAMES,
                        help="递减遮蔽初始比例（默认 0.30）")
    parser.add_argument("--placement-memory", action=argparse.BooleanOptionalAction,
                        help="同侧同牌落点记忆，新训默认启用，续训默认继承")
    parser.add_argument("--rotate-sides", action="store_true", help="训练时每局随机交换双方并旋转落点")
    parser.add_argument("--rotation-context", action="store_true", help="实验性亮牌数量和牌序修正")
    parser.add_argument("--mode-metadata", type=Path, help="离线 replays Parquet 目录")
    parser.add_argument("--non-ranked-weight", type=float, default=1.0,
                        help="非排位对局的主策略损失权重，默认不加权")
    parser.add_argument("--peak-lr", type=float, help="覆盖默认峰值学习率，便于低学习率对照")
    parser.add_argument("--seed", type=int, default=71, help="训练种子；固定验证划分不变")
    parser.add_argument("--discovery-weight", type=float, default=0.3, help="首次出牌辅助损失的权重")
    parser.add_argument("--tail-strength", type=float, default=0.0,
                        help="首牌条件损失的逆频幂次；0 表示不启用")
    parser.add_argument("--mobile-fraction-end", type=float, help="课程最后一轮的移动端可见历史比例")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="每 20 次参数更新一次 EMA；0 表示关闭")
    parser.add_argument("--spatial-weight", type=float, default=0.0, help="落点行列边缘损失权重")
    parser.add_argument("--actor-weight", type=float, default=1.0, help="第二方普通出牌主损失权重")
    parser.add_argument("--fresh-holdout", type=int, help="从原训练分区划出独立保留集，从零训练专用")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dev-only", action="store_true", help="训练只做验证，候选选定后再测试")
    mode.add_argument("--finalize", action="store_true", help="对已选定的验证最优权重首次测试")
    mode.add_argument("--check-arena", action="store_true", help="仅核验全量训练场，不开始训练")
    mode.add_argument("--evaluate-only", action="store_true", help="复核已有目录中的最优权重和测试局")
    mode.add_argument("--pause-before-arena", action="store_true", help="单轮训练在原生博弈前保存断点并暂停")
    mode.add_argument("--resume-before-arena", type=Path, help="从单轮离线断点进入原生博弈，写入新目录")
    mode.add_argument("--resume-games", action="store_true", help="原地恢复单轮原生博弈的最近完整更新")
    return parser


def _train(stack):
    parser = argument_parser()
    args = parser.parse_args()
    if args.post_train and (not args.refine_from or args.hog26_only or args.fresh_holdout is not None
                            or args.finalize or args.evaluate_only or args.check_arena):
        parser.error("--post-train 需要 --refine-from，且仅用于全卡组训练")
    if args.resume_games:
        args.resume_before_arena = args.out
    staged = args.pause_before_arena or args.resume_before_arena is not None
    if staged and (args.epochs != 1 or args.ema_decay):
        parser.error("博弈前断点仅用于单轮、无 EMA 的训练")
    checkpointed = args.epochs == 1 and not args.ema_decay
    if args.hog26_variants and not args.hog26_only:
        parser.error("扩样清单仅适用于 --hog26-only")
    if args.hog26_only:
        if not args.refine_from or args.finalize or args.evaluate_only:
            parser.error("单独速猪后训练需要 --refine-from")
        args.mobile_fraction = args.mobile_fraction_end = 1.
        args.mobile_robust = True
    if not 0 <= args.spatial_weight <= 1 or not .25 <= args.actor_weight <= 4:
        parser.error("空间权重须在 [0,1]，行动方权重须在 [0.25,4]")
    if args.mobile_fraction_end is not None and not 0 <= args.mobile_fraction_end <= 1:
        parser.error("--mobile-fraction-end 必须在 [0,1]")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay 必须在 [0,1)")
    if not 0 < args.masked_games <= 1:
        parser.error("--masked-games 须在 (0,1]，常规训练不能关闭落点遮蔽")
    if not 0 < args.mobile_fraction <= 1 or args.mobile_fraction_end == 0:
        parser.error("常规训练每轮必须包含移动端历史，比例须在 (0,1]")
    if args.check_arena:
        training_core.ops()
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as workdir, ExitStack() as check_stack:
            arena, _ = rl.environment(Path(workdir), stack=check_stack, offline=args.arena == "fl16-offline")
            if args.arena == "fl16-offline":
                round_games.preflight(arena)
        print(json.dumps(arena.training_identity, ensure_ascii=False, indent=2))
        return
    if args.data is None or args.out is None:
        parser.error("训练和评估需要 --data 和 --out")
    if args.epochs < 1 or digest(args.data) != DATA_SHA:
        parser.error("需要原始 252238 局缓存及正整数轮数")
    if args.benchmark and digest(args.benchmark) not in BENCHMARK_HASHES:
        parser.error("对照计数文件摘要不匹配")
    if not 0 <= args.discovery_weight <= 1 or not 0 <= args.seed < 2**32:
        parser.error("首次出牌权重须在 [0,1]，种子须为 uint32")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data) as data:
        n, z, tags, cards = data["n"], data["z"], data["tags"], data["cards"].tolist()
    train, dev, test = split(n)
    if args.fresh_holdout is not None:
        if not 0 <= args.fresh_holdout < 2**32 or not args.dev_only or args.refine_from or args.benchmark or args.rotate_sides:
            parser.error("独立保留集只用于从零训练、仅验证模式，不能加载旧权重或旋转交换")
        train, dev, test = scratch_partition(z, n, (train, dev, test), args.fresh_holdout)
    if not math.isfinite(args.non_ranked_weight) or args.non_ranked_weight <= 0:
        parser.error("--non-ranked-weight 须为有限正数")
    if args.non_ranked_weight != 1 and not args.mode_metadata:
        parser.error("加权需要 --mode-metadata")
    if args.peak_lr is not None and (not math.isfinite(args.peak_lr) or args.peak_lr <= 0):
        parser.error("--peak-lr 须为有限正数")
    out = args.out
    if args.evaluate_only or args.finalize:
        saved = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
        has_hog26 = "hog26_recipe" in saved
        verify_histories(z, n, (train, dev, test), rotate_sides=has_hog26)
        if args.finalize:
            if any((out / file).exists() for file in ("test.json", "benchmark.npz")):
                parser.error("测试报告已存在，请使用 --evaluate-only")
        if args.finalize or "replay_recipe" in saved:
            verify_selection(out)
        verify_partitions(out, tags, (train, dev, test))
        sides = None
        if has_hog26:
            sides = hog26.winning_sides(tags, cards, z, n)[np.sort(test)]
        tables, test, n = subset_tables(z, n, test, "cuda")
        compare(out, args.benchmark, cards, tables, test, n, save=args.finalize, sides=sides)
        return
    if args.discovery_weight <= 0:
        parser.error("全量回放训练要求首牌监督权重大于零")
    round_target = len(train)
    volume_rng = np.random.default_rng(args.seed + 2**35)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = stack.enter_context(out.with_name(out.name + ".lock").open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("训练输出目录已有任务运行")
    if args.resume_games:
        if not (out / "arena-progress.pt").is_file() or any((out / name).exists() for name in
                ("PAUSE", "metrics.jsonl", "selection.json", "best.pt", "test.json")):
            parser.error("无可恢复的博弈断点、仍有 PAUSE 标记或已进入选轮阶段")
    elif out.exists():
        parser.error("训练输出目录已存在")
    parent_sha = state = None
    if args.refine_from:
        parent = args.refine_from
        verify_partitions(parent, tags, (train, dev, test))
        state, parent_sha = load_checkpoint(parent, cards)
        if args.placement_memory is False and "placement.cell.weight" in state["weights"]:
            parser.error("续训不能删除父模型已有的落点记忆")
        if args.post_train or "rl_recipe" in state or "reinforcement" in state["metrics"]:
            verify_selection(parent)
        if "hog26_tactics" in state:
            args.hog26_tactics = True
        if "ladder" in state:
            args.hog26_ladder = True
    from . import neural
    inherited = state is not None and state.get("hog26_tactics", {}).get("recipe") == neural.RECIPE
    if args.champion_wins and not args.champion_replays:
        parser.error("原生胜局辅助需要同时训练终极冠军回放")
    if args.champion_replays and (not inherited or args.epochs != 1 or not args.frozen_hog):
        parser.error("终极冠军补训需要已测的纯神经父模型及单轮冻结对手")
    if args.pace_search:
        parser.error("人为时机扰动已从新训练移除")
    if args.frozen_hog:
        if not args.hog26_only or not args.hog26_ladder:
            parser.error("纯神经专精需要速猪后训练和冻结对照")
    elif args.hog26_only or args.hog26_tactics or args.hog26_ladder or args.clean_hog or args.neural_warm:
        parser.error("速猪新训练只支持纯神经配方；请用已验收父模型及 --frozen-hog")
    elif state is not None and any(k in state for k in ("hog26_prior", "hog26_prior_applied")):
        parser.error("旧人工校准权重不能作为普通续训的父模型")
    if args.hog26_tactics and (not args.hog26_only or args.arena != "fl16-offline" or args.ema_decay):
        parser.error("局势策略需要 --hog26-only --arena fl16-offline，EMA 尚不包含局势头")
    training_core.ops()
    if not args.pause_before_arena:
        if args.arena == "fl16-offline" and not args.resume_games:
            arena_runtime.space_check(out.parent, 2 * args.epochs * volume.ARENA_GAMES)
        arena, runtime = rl.environment(out.parent / (out.name + ".arena"), stack=stack,
                                        offline=args.arena == "fl16-offline")
        if args.arena == "fl16-offline":
            round_games.preflight(arena)
    rewards = rl.outcomes(args.rl_replays, tags, train, "cuda")
    ppo_rng = np.random.default_rng(args.seed + 2**33)
    duel_rng = np.random.default_rng(args.seed + 2**34)
    decks = duel.pool(cards)
    ranking = args.duel_ranking or args.data.with_name("duel-ranking.json")
    if args.frozen_hog:
        players = {"general": neural.frozen(args.frozen_hog, cards, tags, split(n), "cuda")}
    else:
        players = duel.load_players(ranking, args.data.parent, cards, tags, split(n), "cuda")
    mode_weights = None
    if args.mode_metadata:
        modes_by_match = load_modes(args.mode_metadata, tags)
        if args.non_ranked_weight != 1:
            mode_weights = torch.as_tensor(
                np.where(modes_by_match != "Ranked", args.non_ranked_weight, 1.0),
                device="cuda", dtype=torch.float32)
    if not 0 <= args.tail_strength <= 1:
        parser.error("--tail-strength 须在 [0,1]")
    rarity_weight = None
    if args.tail_strength:
        counts = first_play_counts(z, n, train, len(cards) + 1)
        rarity_weight = torch.as_tensor(tail_weights(counts, args.tail_strength), device="cuda")
    teacher = None
    if state is None:
        model = fresh_policy(placement_memory=args.placement_memory is not False)
        peak = .0006
    else:
        model = Policy.from_weights(state["weights"])
        if args.post_train:
            teacher = deepcopy(model).eval().requires_grad_(False).cuda()
        peak = 1e-6
    if args.peak_lr is not None:
        peak = args.peak_lr
    rotate_sides = args.rotate_sides or bool(state and state.get("rotate_sides"))
    sides = hog26.winning_sides(tags, cards, z, n)
    training_sides = sides
    hog_recipe = hog26.ROUND_RECIPE
    if args.hog26_variants:
        training_sides = hog26.expanded_sides(args.hog26_variants, tags, cards, z, n, sides)
        hog_recipe = hog26.ROUND_VARIANT_RECIPE
    hog_train = hog26.select(train, training_sides)
    verify_histories(z, n, (train, dev, test), rotate_sides=True)
    new_branch = args.placement_memory is True and model.placement is None
    if new_branch:
        model.placement = PlacementMemory()
    new_rotation = args.rotation_context and model.rotation is None
    if new_rotation:
        model.rotation = RotationContext()
    if args.resume_games:
        verify_partitions(out, tags, (train, dev, test))
        if json.loads((out / "arena-runtime.json").read_text()) != arena.training_identity:
            raise ValueError("恢复时训练环境发生变化")
    else:
        out.mkdir(parents=True, exist_ok=False)
        if not args.pause_before_arena:
            (out / "arena-runtime.json").write_text(json.dumps(arena.training_identity, indent=2))
        for name, indices in zip(("train", "dev", "test"), (train, dev, test)):
            np.savetxt(out / (name + ".txt"), tags[indices], fmt="%s")
    tables = [pack(z, n, mode, "cuda") for mode in (False, True)]
    new_confidence = model.confidence is None
    if new_confidence:
        model.confidence = confidence_head()
    model.cuda()
    opponent = opponent_tasks(cards, state, training=True).cuda()
    shared = [p for name, p in model.named_parameters() if not name.startswith(("placement.", "rotation.", "confidence."))]
    groups = [{"params": shared}]
    conf_lr = volume.REPLAY_RECIPE["confidence_lr" if new_confidence else "confidence_resume_lr"]
    groups.append(dict(params=model.confidence.parameters(), head_peak=conf_lr))
    if model.rotation is not None:
        groups.append({"params": model.rotation.parameters(), "scale": 5.0 if new_rotation else 1.0})
    mask_rng = torch.Generator(device="cuda").manual_seed(args.seed + 2**32 + 1)
    swap_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    if model.placement is not None:
        groups.append({"params": model.placement.parameters(), "scale": 5.0 if new_branch else 1.0})
    new_tasks = state is not None and "opponent" not in state
    groups.append({"params": opponent.readout.parameters(), "scale": 5.0 if new_tasks else 1.0})
    upgrade = state is not None and state.get("opponent_recipe") not in (V2_RECIPE, RECIPE)
    groups.append({"params": opponent.refinement.parameters(), "scale": 5.0 if upgrade else 1.0})
    temporal_lr = RECIPE["resume_lr"] if state and state.get("opponent_recipe") == RECIPE else RECIPE["temporal_lr"]
    # 新训时序头从零输出开始，延长预热并保留后段学习率，避免最后几百批记牌学习不足。
    groups.append({"params": opponent.temporal.parameters(), "head_peak": temporal_lr,
                   "scratch_temporal": state is None})
    heads = rl.restore(state).cuda()
    if args.frozen_hog:
        config = neural.initialize(model, heads, state, parent_sha, args.clean_hog, args.neural_warm)
        if args.champion_replays:
            from . import champion
            if "champion" not in config:
                if not config.get("sequence") or not config.get("towers"):
                    parser.error("需要具备公开序列和六塔分支的神经速猪")
                heads.tactics.enable_champion()
                with torch.no_grad():
                    heads.gate.weight.zero_()
                    heads.gate.bias.zero_()
            config = dict(config, champion=champion.RECIPE)
            if args.champion_wins:
                if digest(args.champion_wins) != champion.WINS["sha256"]:
                    parser.error("原生训练胜局摘要不符")
                config["native_wins"] = champion.WINS
        strategy = dict(hog26_tactics=config, ladder=ladder.MIRROR, general_sha256=neural.BASELINE)
    else:
        strategy = {}
    duel_recipe = rl.RECIPE if args.hog26_ladder else duel.RECIPE
    critic = rl.offline_critic(state).cuda()
    value_lr = volume.REPLAY_RECIPE["critic_resume_lr" if state and "offline_critic" in state else "critic_lr"]
    groups.append({"params": critic.parameters(), "head_peak": value_lr})
    params = list(model.parameters()) + list(opponent.parameters()) + list(critic.parameters())
    ppo_groups = [{"params": model.parameters(), "lr": rl.RECIPE["actor_lr"]},
                  {"params": [*heads.value.parameters(), *heads.gate.parameters()], "lr": rl.RECIPE["critic_lr"]}]
    if args.hog26_tactics:
        ppo_groups.append({"params": heads.tactics.parameters(), "lr": strategy["hog26_tactics"]["recipe"]["lr"]})
    ppo_opt = torch.optim.AdamW(ppo_groups, weight_decay=0.)
    duel_opt = (torch.optim.AdamW(model.parameters(), lr=duel.RECIPE["lr"], weight_decay=0.)
                if args.fresh_holdout is None and not args.hog26_ladder else None)
    opt = torch.optim.AdamW(groups, lr=peak, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    ema_model = deepcopy(model).requires_grad_(False) if args.ema_decay else None
    ema_opponent = deepcopy(opponent).requires_grad_(False) if args.ema_decay else None
    ema_initialized = False
    spell_table = spells.spell_mask(cards, "cuda")
    if args.hog26_only:
        hog_train = volume.specialist_pool(hog_train, training_sides, tables[1], opponent, spell_table)
    hog_target = len(hog_train)
    if not hog_target:
        raise ValueError("速猪训练分区没有符合条件的胜局")
    if args.resume_games:
        if not np.array_equal(np.loadtxt(out / "hog26_train.txt", dtype=str, ndmin=1), tags[hog_train]):
            raise ValueError("速猪专精分区已变化")
    else:
        np.savetxt(out / "hog26_train.txt", tags[hog_train], fmt="%s")
    parent_params = None
    joint_counts = None
    if teacher is not None:
        parent_params = dict(teacher.named_parameters())
        parent_counts = np.empty((len(dev), 1 + len(MOBILE_SCENARIOS)), dtype=np.int64)
        joint_counts = np.empty_like(parent_counts)
        parent_dev = evaluate_scenarios(teacher, tables, dev, n, opponent=None, spell_table=None,
                                        scenarios=MOBILE_SCENARIOS, joint_counts=parent_counts)
        mobile_joint(parent_dev)
    best_key = (math.inf, math.inf)
    for epoch in range(1, args.epochs + 1):
        model.train()
        opponent.train()
        spell_totals = torch.zeros(6, dtype=torch.float64, device="cuda")
        rl_stats = torch.zeros(3, dtype=torch.float64, device="cuda")
        training_stats = torch.zeros((2, 3), dtype=torch.float64, device="cuda")
        forecast_counts = torch.zeros(len(HORIZONS), dtype=torch.long, device="cuda")
        start = time.monotonic()
        plan = [] if args.hog26_only else volume.training_batches(train, n, rng)
        mobile_last = args.mobile_fraction if args.mobile_fraction_end is None else args.mobile_fraction_end
        fraction = mobile_schedule(args.mobile_fraction, mobile_last, (epoch - 1)/max(1, args.epochs - 1))
        modes = history_modes(rng, len(plan), fraction)
        mask_totals = torch.zeros(3, dtype=torch.long, device="cuda")
        mobile_games = mobile_events = total_events = 0
        # 专精阶段只使用训练分区，设备视角固定为胜方，不再随机交换。
        post = volume.training_batches(hog_train, n, rng)
        extra, swaps, selections = volume.prepare(plan, post, modes, tables, training_sides, rotate_sides,
                                                   swap_rng, opponent, spell_table, volume_rng, round_target, n)
        extra_games = sum(len(ids) for ids, _ in extra)
        usage = volume.coverage(train, plan, extra, post, selections)
        distinct = volume.distinct_games(usage, round_target)
        coverage = volume.coverage_record(out, epoch, usage, resume=args.resume_games)
        steps = volume.optimizer_steps(plan, extra, post, modes)
        views = plan + extra + post
        task_games = torch.zeros(len(volume.TASKS), device="cuda", dtype=torch.long)
        general_games = post_games = 0
        post_lr = min(peak, hog26.RECIPE["lr_cap"])
        # 仅专精的辅助配额可能循环同一批胜局数十次。按独立样本比例控制共享策略的累计步长。
        auxiliary_lr = post_lr * hog_target / round_target
        post_stats = torch.zeros(2, dtype=torch.float64, device="cuda")
        anchor_stats = torch.zeros(3, dtype=torch.float64, device="cuda")
        recipe = dict(lr_schedule=quality.SCHEDULE, placement_memory=model.placement is not None, **strategy)
        if args.post_train:
            recipe["post_train"] = quality.POST
        if checkpointed:
            boundary_key = boundary.identity(args, out, parent_sha, players, cards, round_target)
            boundary_key.update(**recipe, hog26_games=hog_target, data_sha256=DATA_SHA, hog_recipe=hog_recipe, rl_recipe=rl.RECIPE,
                                duel_recipe=duel_recipe, opponent_recipe=RECIPE, spell_recipe=spells.RECIPE,
                                replay_recipe=volume.REPLAY_RECIPE, task_unique_games=distinct, task_coverage=coverage)
            boundary_key = json.loads(json.dumps(boundary_key))
        if args.champion_replays and args.resume_before_arena is not None:
            import shutil
            if digest(args.champion_replays) != champion.RECIPE["sha256"]:
                raise ValueError("终极冠军训练数据已变化")
            if not args.resume_games:
                for name in ("champion_train.txt", "champion.json"):
                    shutil.copyfile(args.resume_before_arena / name, out / name)
            boundary_key["champion_training"] = champion.evidence(out)
        if args.resume_before_arena is not None:
            saved, counts = boundary.load(args.resume_before_arena, boundary_key, model, opponent, heads,
                                          offline_critic=critic)
            for key, value in (("spell", spell_totals), ("rl", rl_stats), ("opponent", training_stats),
                               ("forecast", forecast_counts), ("mask", mask_totals), ("post", post_stats),
                               ("tasks", task_games)):
                value.copy_(saved[key])
            if args.post_train:
                anchor_stats.copy_(saved["anchor"])
            general_games, post_games = counts["general_games"], counts["games"]
            mobile_games, mobile_events, total_events = counts["mobile_games"], counts["mobile_events"], counts["events"]
            if counts != boundary.plan_counts(plan, post, modes, n, hog_target, post_stats, task_games, extra):
                raise ValueError("断点批次、任务或事件数不符")
        replay_plan = [] if args.resume_before_arena is not None else steps
        # 仅保留参数引用，优化器原位更新后下一批直接读取新值。
        policy_params = dict(model.named_parameters())
        opponent_params = dict(opponent.named_parameters())
        head_params = dict(critic.named_parameters())
        offsets, spell_weights = spells.loss_settings(spell_table.device)
        for k, update in enumerate(replay_plan):
            index, mobile, specialist = update.index, update.mobile, update.specialist
            ids, length = views[index]
            primary = 0 if update.auxiliary else len(ids)
            before_post = len(steps) - len(post)
            step = (epoch - 1) * before_post + k + 1
            if specialist:
                lr = post_lr
                rate = None
            else:
                progress = step / (args.epochs * before_post)
                factor = quality.lr_factor(step, args.epochs * before_post)
                lr = auxiliary_lr if update.auxiliary else peak * factor
                rate = mask_schedule(args.masked_games, progress)
            for group in opt.param_groups:
                if specialist:
                    group["lr"] = post_lr
                elif "head_peak" in group:
                    head_factor = (quality.lr_factor(step, args.epochs * before_post, scratch_temporal=True)
                                   if group.get("scratch_temporal") else factor)
                    group["lr"] = group["head_peak"] * head_factor * (hog_target / round_target if update.auxiliary else 1.)
                else:
                    group["lr"] = lr * group.get("scale", 1.0)
            events = int(n[ids].sum())
            total_events += events
            if mobile:
                mobile_games += len(ids)
                mobile_events += events
            swap, selected = swaps[index], selections[index]
            batch, history = replay_view(tables, ids, length, swap, selected, mobile, specialist or args.mobile_robust,
                                         rate, mask_rng, mask_totals)
            if specialist:
                post_games += primary
            else:
                general_games += primary
                if update.paired is not None:
                    j = update.paired
                    group, _ = views[j]
                    view, masked = replay_view(tables, group, length, swaps[j], selections[j], True, True,
                                               None, mask_rng, mask_totals)
                    batch = torch.cat((batch, view))
                    history = torch.cat((history, masked))
                    selected = torch.cat((selected, selections[j]))
                    swap = torch.cat((swap, swaps[j]))
                    ids = np.concatenate((ids, group))
                    added = int(n[group].sum())
                    mobile_games += len(group)
                    mobile_events += added
                    total_events += added
            batch_ids = torch.as_tensor(ids, device="cuda")
            weight = None if mode_weights is None else mode_weights[batch_ids]
            outcome = rewards[batch_ids]
            outcome = torch.where(swap, -outcome, outcome)
            target = batch[:, 1:, :6].long()
            opt.zero_grad(set_to_none=True)
            labels = opponent.targets(batch)
            forecast_counts += ((labels[2] >= 0) & selected[:, None, 2:5]).sum((0, 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actor_weight = hog26.RECIPE["actor_weight"] if specialist else args.actor_weight
                outputs = training_core.ops().replay_objective(
                    history, target, selected, outcome, weight, rarity_weight, labels,
                    policy_params, opponent_params, head_params, spell_table, offsets, spell_weights,
                    RECIPE["weights"], RECIPE["residual_scale"],
                    (quality.POST if args.post_train else rl.RECIPE)["awr_weight"], rl.RECIPE["value_weight"],
                    actor_weight, args.spatial_weight, args.discovery_weight, torch.is_autocast_enabled(),
                    update.auxiliary, primary, volume.REPLAY_RECIPE["confidence_scale"],
                    parent_params, quality.POST["anchor_weight"] if args.post_train else 0.,
                )
                loss, totals, offline_stats, spell_stats = outputs[:4]
                if args.post_train:
                    anchor_stats += outputs[4]
                training_stats += totals
                rl_stats += offline_stats
                spell_totals += spell_stats
            if specialist:
                post_stats[0] += loss.detach()
                post_stats[1] += ((target[..., 1] == 2) & (target[..., 2] > 0)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            task_games += selected.sum(0)
            if (k + 1) % 100 == 0 or k + 1 == len(replay_plan):
                print(f"回放 {k+1}/{len(replay_plan)} 批，全卡组 {general_games} 局，专精 {post_games} 局次", flush=True)
            if ema_model is not None and (step % 20 == 0 or k in (before_post - 1, len(replay_plan) - 1)):
                decay = args.ema_decay if ema_initialized else 0.0
                update_ema(ema_model, model, decay)
                update_ema(ema_opponent, opponent, decay)
                ema_initialized = True
        task_counts = dict(zip(volume.TASKS, task_games.tolist(), strict=True))
        if (post_games != hog_target or general_games != (0 if args.hog26_only else round_target)
                or task_counts != dict.fromkeys(volume.TASKS, round_target) or mask_totals[2].item() != round_target):
            raise ValueError("回放训练实际有效局次不达标")
        if args.champion_replays and args.resume_before_arena is None:
            champion.fit(args.champion_replays, cards, model, heads, out, args.seed)
            if args.champion_wins:
                champion.fit_wins(args.champion_wins, parent_sha, state, model, heads, args.seed)
        if args.champion_replays:
            recipe["champion_training"] = boundary_key["champion_training"] = champion.evidence(out)
        post_info = {}
        if args.post_train:
            post_info["post_training"] = dict(parent_sha256=parent_sha, anchor=quality.anchor_report(anchor_stats),
                                               parent_dev=parent_dev)
        if checkpointed and not args.resume_games:
            stats = dict(spell=spell_totals, rl=rl_stats, opponent=training_stats, forecast=forecast_counts, mask=mask_totals,
                         post=post_stats, tasks=task_games)
            if args.post_train:
                stats["anchor"] = anchor_stats
            if not all(torch.isfinite(v).all() for v in stats.values()):
                raise ValueError("离线统计异常")
            counts = boundary.plan_counts(plan, post, modes, n, hog_target, post_stats, task_games, extra)
            if (general_games, post_games, total_events, mobile_games, mobile_events) != tuple(
                    counts[k] for k in ("general_games", "games", "events", "mobile_games", "mobile_events")):
                raise ValueError("实训批次和计划不符")
            dev_metrics = evaluate_scenarios(model, tables, dev, n, spell_table=spell_table,
                                             opponent=opponent, scenarios=MOBILE_SCENARIOS, joint_counts=joint_counts)
            pending = dict(**post_info, epoch=epoch, complete=False, dev=dev_metrics,
                           train_opponent=opponent_report(training_stats, forecast_counts=forecast_counts),
                           hog26=evaluate_hog26(model, tables, dev, n, sides),
                           train_recipe=dict(**recipe, hog26_only=args.hog26_only,
                                             mask_version=MASK_VERSION, masked_games=args.masked_games,
                                             replay=volume.REPLAY_RECIPE, scenarios=MOBILE_SCENARIOS),
                           task_unique_games=distinct, task_coverage=coverage,
                           train_history_mix=counts, train_spells=spells.training_report(spell_totals),
                           train_mask=dict(zip(("eligible", "hidden", "games"), mask_totals.tolist(), strict=True),
                                           validation_rate=MASK_VALIDATION_RATE))
            if args.post_train:
                quality.evidence(out, pending, parent_counts, joint_counts, MOBILE_SCENARIOS)
                quality.verify(out, pending, boundary_key, MOBILE_SCENARIOS)
            validate_mask_record(pending)
            validate_opponent_record(pending)
            volume.verify_coverage(out, pending, round_target, specialist=args.hog26_only)
            spells.validate_record(pending)
            (out / "pending-dev.json").write_text(json.dumps(pending, allow_nan=False, indent=2))
            boundary.save(out, boundary_key, model, opponent, heads, stats, counts, offline_critic=critic)
        if args.pause_before_arena:
            print("已保存未完成轮次的离线断点，仍需 PPO、双模型对战和最终验证。")
            return
        recovery = None
        if checkpointed:
            from .progress import Progress

            modules = dict(model=model, heads=heads, ppo=ppo_opt)
            if duel_opt is not None:
                modules["duel"] = duel_opt
            key = dict(offline=args.arena == "fl16-offline", runtime=runtime,
                       pending=boundary.fingerprint(out / "pending-arena.pt"), identity=boundary_key)
            recovery = Progress(out, key, modules, resume=args.resume_games)
        if args.arena == "fl16-offline":
            arena.check_reference()
            arena_start = time.monotonic()
            parallel = round_games.parallel_arena(out, arena, runtime, cards)
        else:
            parallel = None
        if args.hog26_ladder:
            options = dict(stats=rl_stats, progress=recovery, arena=parallel, runtime=runtime,
                           config=strategy["hog26_tactics"], seed=args.seed)
            reinforcement = ladder.play(out, epoch, model, heads, ppo_opt, cards, ppo_rng, **options)
        else:
            reinforcement = round_games.ppo(out, epoch, volume.ARENA_GAMES, arena, runtime, model, heads,
                                             ppo_opt, cards, ppo_rng, rl_stats, progress=recovery, parallel=parallel,
                                             config=strategy.get("hog26_tactics"))
        if args.arena == "fl16-offline":
            arena.check_reference()
        if args.hog26_ladder:
            duels = ladder.play(out, epoch, model, heads, ppo_opt, cards, duel_rng, opponent=players["general"], **options)
        else:
            duels = round_games.cross(out, epoch, volume.ARENA_GAMES, arena, runtime, players, decks,
                                      duel_rng, cards, model, duel_opt, progress=recovery, parallel=parallel)
        if args.arena == "fl16-offline":
            arena.check_reference()
            arena_elapsed = time.monotonic() - arena_start
        if ema_model is not None:
            update_ema(ema_model, model, args.ema_decay)
        eval_model = ema_model if ema_model is not None else model
        eval_opponent = ema_opponent if ema_opponent is not None else opponent
        metrics = evaluate_scenarios(
            eval_model, tables, dev, n, spell_table=spell_table, opponent=eval_opponent,
            scenarios=MOBILE_SCENARIOS, joint_counts=joint_counts,
        )
        score = metrics["mobile"]["card_nll"] + metrics["mobile"]["cell_nll"]
        if not math.isfinite(score):
            raise ValueError("验证损失异常")
        record = {"epoch": epoch, "dev": metrics, "score": score, "seconds": round(time.monotonic() - start, 2)}
        record["reinforcement"] = reinforcement
        record["duels"] = duels
        if parallel is not None:
            record["arena_timing"] = dict(seconds=arena_elapsed, resumed=args.resume_games,
                                          batches=parallel.timings)
        record["task_games"] = task_counts
        record["task_unique_games"] = distinct
        record["task_coverage"] = coverage
        hog_dev = evaluate_hog26(eval_model, tables, dev, n, sides)
        total_loss, plays = post_stats.tolist()
        record["hog26"] = dict(recipe=hog_recipe, games=post_games, unique_games=len(hog_train), steps=len(post),
                               lr=post_lr, plays=int(plays), loss=total_loss / len(post),
                               dev_games=hog_dev["games"], dev=hog_dev["metrics"],
                               mobile_joint=hog_dev["mobile_joint"])
        hog26.validate(record, mobile_joint)
        record["train_spells"] = spells.training_report(spell_totals)
        record["train_history_mix"] = {
            "target_mobile_batch_fraction": fraction,
            "mobile_batches": sum(s.mobile or s.paired is not None for s in steps),
            "general_mobile_batches": int(modes.sum()),
            "auxiliary_batches": sum(s.auxiliary or s.paired is not None for s in steps),
            "batches": len(steps), "auxiliary_games": extra_games,
            "mobile_games": mobile_games,
            "games": general_games + post_games, "general_games": general_games,
            "mobile_raw_events": mobile_events,
            "raw_events": total_events,
        }
        record["train_recipe"] = {
            **recipe,
            "replay": volume.REPLAY_RECIPE,
            **({"parallel_arena": round_games.PARALLEL} if parallel else {}),
            "round_games": round_target, "hog26_games": hog_target, "arena_games": volume.ARENA_GAMES, "arena": args.arena,
            "hog26_only": args.hog26_only, "peak_lr": peak, "non_ranked_weight": args.non_ranked_weight,
            "seed": args.seed, "discovery_weight": args.discovery_weight, "tail_strength": args.tail_strength,
            "spatial_weight": args.spatial_weight, "actor_weight": args.actor_weight,
            "mobile_fraction_start": args.mobile_fraction, "mobile_fraction_end": mobile_last,
            "mask_version": MASK_VERSION, "masked_games": .75 if args.mobile_robust else args.masked_games,
            "scenarios": MOBILE_SCENARIOS,
            "mask_sampling": "balanced" if args.mobile_robust else "decay",
            "ema_decay": args.ema_decay, "fresh_holdout": args.fresh_holdout,
        }
        record["mobile_joint"] = mobile_joint(metrics)
        eligible, hidden_cells, affected = mask_totals.tolist()
        record["train_mask"] = dict(eligible=eligible, hidden=hidden_cells, games=affected,
                                    validation_rate=MASK_VALIDATION_RATE)
        round_games.validate(out, record, decks, round_target, cards=cards)
        validate_mask_record(record)
        spells.validate_record(record)
        record["train_opponent"] = opponent_report(training_stats, forecast_counts=forecast_counts)
        validate_opponent_record(record)
        if args.post_train:
            record.update(post_info)
            quality.evidence(out, record, parent_counts, joint_counts, MOBILE_SCENARIOS)
            quality.verify(out, record, dict(**recipe, parent_sha256=parent_sha), MOBILE_SCENARIOS)
        print(json.dumps(record), flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        key = selection_key(record)
        if key < best_key:
            best_mobile_joint = record["mobile_joint"]
            best_key = key
            best = score
            torch.save(
                {
                    **recipe,
                    "mask_version": MASK_VERSION,
                    "replay_recipe": volume.REPLAY_RECIPE,
                    "spell_recipe": spells.RECIPE,
                    "hog26_recipe": hog_recipe,
                    "rl_recipe": rl.RECIPE,
                    "duel_recipe": duel_recipe,
                    **({"parallel_arena": round_games.PARALLEL} if parallel else {}),
                    "round_games": round_target, "hog26_games": hog_target,
                    "arena_games": volume.ARENA_GAMES,
                    "rl_heads": heads.state_dict(),
                    "offline_critic": critic.state_dict(),
                    "weights": eval_model.state_dict(),
                    "opponent": eval_opponent.state_dict(),
                    "opponent_recipe": RECIPE,
                    "cards": cards,
                    "metrics": record,
                    "data_sha256": DATA_SHA,
                    "epochs": args.epochs,
                    "parent_sha256": parent_sha,
                    "rotate_sides": rotate_sides,
                },
                out / "tmp.pt",
            )
            (out / "tmp.pt").replace(out / "best.pt")
    selection = {"sha256": digest(out / "best.pt"), "score": best, "epochs": args.epochs}
    selection["mobile_joint"] = best_mobile_joint
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    if not args.dev_only:
        verify_selection(out)
        compare(out, args.benchmark, cards, tables, test, n, sides=sides)


def paired_intervals(best, baseline, repeats=2000, *, names=("card", "cell", "joint")):
    """对整局配对重采样，保留同局动作间的相关性。"""
    if not np.array_equal(best[:, 0], baseline[:, 0]):
        raise ValueError("两模型计分样本不同")
    rng = np.random.default_rng(71)
    delta = best[:, 1:] - baseline[:, 1:]
    rates = []
    for _ in range(repeats):
        idx = rng.integers(len(best), size=len(best))
        rates.append(delta[idx].sum(0) / best[idx, 0].sum())
    limits = np.quantile(rates, [0.025, 0.975], axis=0)
    return dict(zip(names, limits.T.tolist(), strict=True))


def verify_metrics(current, saved, path="测试"):
    """复核各分区、场景和辅助任务。样本数与摘要精确比较，浮点指标允许推理舍入误差。"""
    if isinstance(current, dict):
        if not isinstance(saved, dict) or current.keys() != saved.keys():
            raise ValueError(f"{path} 指标字段不一致")
        for key, value in current.items():
            verify_metrics(value, saved[key], f"{path}.{key}")
    elif isinstance(current, float):
        if (type(saved) not in (float, int) or not math.isfinite(current)
                or not math.isclose(current, saved, rel_tol=0., abs_tol=1e-6)):
            raise ValueError(f"{path} 复算数值不一致")
    elif type(current) is not type(saved) or current != saved:
        raise ValueError(f"{path} 复核不符")


def compare(out, benchmark, cards, tables, test, n, *, save=True, sides=None):
    state, sha = load_checkpoint(out, cards, verify_report=not save)
    model = Policy.from_weights(state["weights"]).cuda()
    per_game = np.zeros((len(n), 4), dtype=np.int64)
    opponent = opponent_tasks(cards, state).cuda() if "opponent" in state else None
    metrics = evaluate_scenarios(
        model, tables, test, n, per_game=per_game, opponent=opponent, spell_table=spells.spell_mask(cards, "cuda"),
        scenarios=MOBILE_SCENARIOS if "mobile_joint" in state["metrics"] else {},
    )
    best = {"sha256": sha, "epoch": state["metrics"]["epoch"], "test": metrics}
    if "mobile_joint" in state["metrics"]:
        best["mobile_joint"] = mobile_joint(metrics)
    if "hog26_recipe" in state:
        if sides is None:
            raise ValueError("缺少速猪测试分区")
        best["hog26"] = evaluate_hog26(model, tables, test, n, sides)
    report = {"best": best}
    tags = np.loadtxt(out / "test.txt", dtype=str)
    if benchmark:
        with np.load(benchmark, allow_pickle=False) as prior:
            if not np.array_equal(prior["tags"], tags):
                raise ValueError("对照测试局编号或顺序不一致")
            report["baseline"] = json.loads(prior["report"].item())
            report["mobile_delta_ci95"] = paired_intervals(per_game[test], prior["counts"])
    if save:
        np.savez(out / "benchmark.npz", tags=tags, counts=per_game[test], report=json.dumps(best))
        (out / "test.json").write_text(json.dumps(report, indent=2))
    else:
        if "replay_recipe" in state:
            verify_metrics(best, json.loads((out / "test.json").read_text())["best"])
        elif "mobile_joint" in best:
            saved = json.loads((out / "test.json").read_text())["best"]
            if "hog26" in best:
                prior = saved.get("hog26", {})
                current = best["hog26"]
                if prior.get("games") != current["games"] or not math.isclose(
                    prior.get("mobile_joint", math.nan), current["mobile_joint"], abs_tol=1e-6
                ):
                    raise ValueError("速猪测试样本数或联合命中率与原始报告不符")
                for name, scenario in current["metrics"].items():
                    for key in ("plays", "card_nll", "cell_nll", "card", "cell", "joint"):
                        if not math.isclose(scenario[key], prior["metrics"][name][key], abs_tol=1e-6):
                            raise ValueError(f"复核速猪场景 {name} 的 {key} 与原始测试不符")
            for name in MOBILE_SCENARIOS:
                for key in ("card_nll", "cell_nll", "card", "cell", "joint"):
                    if not math.isclose(metrics[name][key], saved["test"][name][key], abs_tol=1e-6):
                        raise ValueError(f"复核移动端场景 {name} 的 {key} 与原始测试不符")
        with np.load(out / "benchmark.npz", allow_pickle=False) as recorded:
            if "replay_recipe" in state:
                verify_metrics(best, json.loads(recorded["report"].item()))
            if not np.array_equal(recorded["tags"], tags) or not np.array_equal(recorded["counts"], per_game[test]):
                raise ValueError("复核时逐局计数或对局顺序与原始测试不符")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
