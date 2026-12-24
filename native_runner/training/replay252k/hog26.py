"""从本仓精确卡组清单提取速猪胜局，按回放编号绑定训练分区。"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCAN = Path(__file__).resolve().parents[3] / "artifacts/K/scan"
SCAN_SHA = "820ded620cdd4d34d0cccd0049c351498220c007b7af4e23aae7cb9e6e3cd881"
DECK = ("hog-rider", "ice-golem", "ice-spirit", "skeletons", "musketeer", "cannon", "fireball", "the-log")

LEGACY_PRIOR_SHA256 = "1cb7118ccb7111cf6a52bafe4435c7c0c5ac50532f3eec47e8447d715b7da24d"


def historical_prior(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest() == LEGACY_PRIOR_SHA256


def verify_strategy(state, recipe):
    """兼容历史权重，拒绝新配方与日志不一致。"""
    if not any(k in item for item in (state, recipe) for k in ("hog26_prior", "hog26_prior_applied")):
        return
    applied = state.get("hog26_prior_applied")
    if (not historical_prior(state.get("hog26_prior")) or not historical_prior(recipe.get("hog26_prior"))
            or type(applied) is not bool or recipe.get("hog26_prior_applied") is not applied
            or (applied and recipe.get("hog26_only") is not True)):
        raise ValueError("速猪初始化配方与训练记录不符")


RECIPE = {"version": 1, "scan_sha256": SCAN_SHA, "outcome": "win", "actor_weight": 3.,
          "lr_cap": 0.000004, "passes": 1}


VARIANT_RECIPE = dict(RECIPE, version=2, variants_sha256="082dff41dfdc014c0a1635970698041a4e88bfee9763ae91d3eadedb5c2a350c",
                      selection="exact_hog26_dev_joint")


LEGACY_ROUND_RECIPE = dict(RECIPE, version=3, passes="balanced_to_train_size")
LEGACY_ROUND_VARIANT_RECIPE = dict(VARIANT_RECIPE, version=4, passes="balanced_to_train_size")


ROUND_RECIPE = dict(RECIPE, version=5)
ROUND_VARIANT_RECIPE = dict(VARIANT_RECIPE, version=6)


def expanded_sides(path, tags, cards, z, n, exact):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VARIANT_RECIPE["variants_sha256"]:
        raise ValueError("速猪形态清单摘要不符")
    rows = (dict(replay_tag=tag, source_side=side, source_hog_ticks=ticks, outcome="win")
            for tag, side, _, _, ticks in json.loads(raw))
    sides = _bind(rows, tags, cards, z, n)
    if np.any((exact != 0) & (sides != exact)):
        raise ValueError("扩样清单缺失原版速猪胜局或阵营冲突")
    return sides


def winning_sides(tags, cards, z, n):
    raw = b"".join(p.read_bytes() for p in sorted(SCAN.glob("part-*.jsonl")))
    if hashlib.sha256(raw).hexdigest() != SCAN_SHA:
        raise ValueError(f"速猪专家清单缺失或摘要不符，请用 tools/scan_hog_sides.py 重建 {SCAN}")
    return _bind(map(json.loads, raw.splitlines()), tags, cards, z, n)


def _bind(rows, tags, cards, z, n):
    index = {tag: i for i, tag in enumerate(tags)}
    deck = [cards.index(key) + 1 for key in DECK]
    starts = n.cumsum() - n
    sides = np.zeros(len(tags), dtype=np.int8)
    for row in rows:
        if row["outcome"] != "win":
            continue
        i = index[row["replay_tag"]]
        side = {"team": 1, "opponent": 2}[row["source_side"]]
        events = z[starts[i]:starts[i] + n[i]]
        own = events[(events[:, 1] == side) & (events[:, 0] >= 2)]
        ticks = own[own[:, 0] == deck[0], 3].tolist()
        if sides[i] or not ticks or ticks != row["source_hog_ticks"] or not set(own[:, 0]).issubset(deck):
            raise ValueError(f"速猪出牌与原始记录不符 {tags[i]}")
        sides[i] = side
    return sides


def select(ids, sides):
    selected = ids[sides[ids] > 0]
    if not len(selected):
        raise ValueError("当前分区没有速猪胜局")
    return selected


def validate(record, joint):
    stats = record.get("hog26", {})
    if (stats.get("recipe") not in (RECIPE, VARIANT_RECIPE, LEGACY_ROUND_RECIPE, LEGACY_ROUND_VARIANT_RECIPE,
                                     ROUND_RECIPE, ROUND_VARIANT_RECIPE)
            or stats.get("games", 0) <= 0
            or stats.get("steps", 0) <= 0 or stats.get("plays", 0) < stats["games"]
            or not 0 < stats.get("lr", 0) <= RECIPE["lr_cap"]
            or not math.isfinite(stats.get("loss", math.nan))
            or stats.get("dev_games", 0) <= 0 or stats.get("mobile_joint") != joint(stats["dev"])):
        raise ValueError("速猪后训练或验证记录不完整")
