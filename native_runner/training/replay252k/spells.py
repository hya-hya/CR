"""已决定普通出牌后，学习是否用法术、具体法术及其落点。"""

import math

import torch

from .training_core import ops

# 镜像取决于上一张牌，治疗精灵和灵界女皇也不能按法术编号直接归类。
SPELLS = frozenset("""
arrows barbarian-barrel clone earthquake fireball freeze giant-snowball goblin-barrel
goblin-curse graveyard lightning poison rage rocket royal-delivery the-log tornado vines void zap
""".split())
LEGACY_RECIPE = dict(version=1, cards=sorted(SPELLS), binary=0.5, kind=0.2, exact=0.2, near=0.2)
V2_RECIPE = dict(LEGACY_RECIPE, version=2, negative=1.30)
V3_RECIPE = dict(LEGACY_RECIPE, version=3, negative=1.15)
RECIPE = dict(LEGACY_RECIPE, version=4, negative=1.25)


def spell_mask(cards, device):
    if cards[0] != "<技能>" or not SPELLS.issubset(cards):
        raise ValueError("法术词表不完整")
    return torch.tensor([False, *(key in SPELLS for key in cards)], device=device)


def neighborhood(cell):
    """中心及上下左右，不允许左右边界跨行。"""
    index = (cell - 1).clamp_min(0)
    neighbors = index[..., None] + index.new_tensor([0, -1, 1, -18, 18])
    valid = (neighbors >= 0) & (neighbors < 576) & ((neighbors % 18 - index[..., None] % 18).abs() <= 1)
    return neighbors.clamp(0, 575), valid


def loss_settings(device):
    weights = [RECIPE[key] for key in ("negative", "binary", "kind", "exact", "near")]
    return torch.tensor([0, -1, 1, -18, 18], device=device), weights


def spell_loss(scores, grid, target, spells):
    return ops().spell_loss(scores, grid, target, spells, *loss_settings(target.device))


def training_report(stats):
    active, plays, binary, kind, exact, near = stats.tolist()
    if not 0 < plays < active or not all(map(math.isfinite, (binary, kind, exact, near))):
        raise ValueError("法术监督缺失或损失异常")
    return dict(plays=int(plays), other=int(active - plays), binary=binary / active,
                kind=kind / plays, exact=exact / plays, near=near / plays)


def spell_counts(card, mask, predicted, cell, guess, spells):
    actual = mask & spells[card]
    cast = spells[predicted]
    correct = actual & (predicted == card)
    truth = cell - 1
    near = ((guess // 18 - truth // 18).abs() + (guess % 18 - truth % 18).abs()) <= 1
    return torch.stack([x.sum(1) for x in (
        actual, mask & ~actual, actual & cast, mask & ~actual & cast, correct,
        actual & (guess == truth), actual & near, correct & near, correct & (guess == truth),
    )], 1)


def report(stats):
    plays, other, tp, fp, hit, exact, near, joint, strict = stats.tolist()
    if not 0 < plays or not 0 < other:
        raise ValueError("验证缺少法术或其他出牌")
    return dict(plays=plays, other=other, recall=tp / plays, false_positive=fp / other,
                card=hit / plays, cell=exact / plays, near=near / plays,
                joint_near=joint / plays, joint=strict / plays)


def validate_record(record):
    training = record["train_spells"]
    if min(training["plays"], training["other"]) <= 0 or not all(
        math.isfinite(training[k]) and training[k] >= 0 for k in ("binary", "kind", "exact", "near")
    ):
        raise ValueError("训练法术统计异常")
    modes = record.get("train_recipe", {}).get("scenarios", ("mobile", "mobile_missing"))
    for mode in ("complete", *modes):
        metrics = record["dev"][mode]
        group = metrics["spells"]
        if (min(group["plays"], group["other"]) <= 0
                or group["plays"] + group["other"] != metrics["plays"]
                or not all(0 <= group[k] <= 1 for k in (
                    "recall", "false_positive", "card", "cell", "near", "joint", "joint_near"
                ))):
            raise ValueError(f"{mode} 法术验证统计异常")
