"""从同拍 FAIR 内存观测给火球和滚木生成可用落点与训练目标。"""

from functools import lru_cache

import numpy as np

FIREBALL = 28000000
LOG = 28000011
SPELLS = frozenset((FIREBALL, LOG))
SUPERVISION_WEIGHT = 0.05

CELLS = np.arange(576)
X = CELLS % 18 * 1000 + 500
Y = CELLS // 18 * 1000 + 500

# 16.635.1 的 fireballspell、logprojectile、princesstower 和 king_tower。
FIREBALL_RADIUS = 2500
LOG_HALF_WIDTH = 1950
LOG_HALF_DEPTH = 600
LOG_RANGE = 10100
KING_RADIUS = 1400
SIDE_RADIUS = 1000


@lru_cache(maxsize=1024)
def archetype(data_id):
    from native_runner.training.v4.factory import production_semantic_bundle

    catalog = production_semantic_bundle().entity_archetype_catalog
    return catalog.metadata_for_vocab_id(catalog.runtime_global_vocab_id(data_id or 0))


def overlap(card, x, y, radius=0):
    dx = np.abs(X - x)
    if card == FIREBALL:
        return dx**2 + (Y - y)**2 <= (FIREBALL_RADIUS + radius)**2
    # 策略坐标的己方在下侧，滚木由下往上走。
    return (dx <= LOG_HALF_WIDTH + radius) & (y <= Y + LOG_HALF_DEPTH + radius) & (
        y >= Y - LOG_RANGE - LOG_HALF_DEPTH - radius
    )


def scores(observation, card, legal):
    """按敌方有效覆盖给每格打分。速度外推只用于候选评估。"""
    enemy = 1 - observation.owner
    # 北侧世界坐标旋转到手机策略使用的南侧视角。
    sign = 1 if observation.owner == 1 else -1
    ox, oy = (0, 0) if sign == 1 else (18000, 32000)
    towers = [t for t in observation.towers if t.owner == enemy]
    king = next((t for t in towers if t.tower_kind == "king"), None)
    sides = [t for t in towers if t.tower_kind != "king"]
    quality = np.zeros(576, np.float32)
    if king is None or len(sides) != 2:
        return quality
    king_protected = (
        king.hitpoints == king.max_hitpoints and "activated" not in king.status
        and all(t.hitpoints > 0 for t in sides)
    )
    for tower in towers:
        if tower.hitpoints <= 0 or (tower is king and king_protected):
            continue
        radius = KING_RADIUS if tower is king else SIDE_RADIUS
        x, y = tower.position
        # 偏好同时打到部队与塔。剩余塔血很低时，直接斩杀也有价值。
        value = 0.25 + 0.75 * max(0.0, 1.0 - tower.hitpoints / 600)
        quality[overlap(card, ox + sign*x, oy + sign*y, radius)] += value
    for entity in observation.entities:
        if (
            entity.owner != enemy or not entity.hitpoints or entity.visible is False
            or entity.entity_kind not in ("troop", "building", "unknown", "effect")
        ):
            continue
        if entity.entity_kind != "building" and (card == LOG or entity.entity_kind != "troop"):
            meta = archetype(entity.native_data_global_id)
            if entity.entity_kind != "troop" and (
                not meta.child_kind_known or meta.child_kind not in ("character", "building")
            ):
                continue
            if card == LOG and (not meta.is_airborne_known or meta.is_airborne):
                continue
        if any(entity.position == tower.position for tower in towers):
            continue
        x, y = entity.position
        vx, vy = entity.velocity or (0, 0)
        # 两个预测点加当前位置用于覆盖正在转向或停步的单位。
        value = 0.35 + min(entity.hitpoints, 900) / 900
        for lead, weight in ((0, 0.25), (10, 0.5), (20, 0.25)):
            tx = min(18000, max(0, x + lead * vx))
            ty = min(32000, max(0, y + lead * vy))
            quality[overlap(card, ox + sign*tx, oy + sign*ty)] += weight * value
    quality[~legal] = 0
    if king_protected:
        x, y = king.position
        quality[overlap(card, ox + sign*x, oy + sign*y, KING_RADIUS)] = 0
    return quality
