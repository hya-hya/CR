"""师生对局使用端上的建局规则、按世界独立的老师随机流和分卡组统计。"""

import hashlib
import math

import numpy as np

from native_runner.match_factory import MatchConfig
from native_runner.training.v4.offline_backend_fl16 import _Fl16OfflineBackend

from .hog26_deck import DECK, FORMS

# 本仓卡组池中第 6、9、16、19 组的八张牌。对照组保持双方速猪原配置。
# 其余组装备两张觉醒，保留普通形态的第二槽，避免给专精老师配置不支持的英雄技能。
DOUBLE_EVO = (1, 0, 1, 0, 0, 0, 0, 0)
OPPONENTS = {
    "hog26": (DECK, FORMS),
    "xbow": ((26000001, 26000000, 27000006, 26000084, 28000000, 26000010, 28000011, 27000008), DOUBLE_EVO),
    "lava_balloon": ((26000015, 26000039, 28000008, 26000006, 26000008, 28000000, 26000029, 27000009), DOUBLE_EVO),
    "royal_giant": ((26000050, 28000015, 26000024, 26000084, 28000000, 26000061, 26000044, 26000010), DOUBLE_EVO),
    "pekka_ram": ((26000036, 26000062, 26000050, 26000046, 26000042, 28000000, 26000004, 28000008), DOUBLE_EVO),
}
SCHEDULE = ("hog26", "xbow", "hog26", "lava_balloon", "hog26", "royal_giant", "hog26", "pekka_ram")


def opponent_for(index):
    # 每组 32 个世界内部，各卡组两种阵营的配额完全相同。
    return SCHEDULE[index // 2 % len(SCHEDULE)]


def match_config(seed, side, opponent, *, phone_timing=None):
    if side not in (0, 1):
        raise ValueError("训练阵营无效")
    cards, forms = OPPONENTS[opponent]
    if phone_timing is not None and opponent == "hog26":
        cards = tuple(phone_timing["human_deck"])
    return MatchConfig(
        deck0=cards if side else DECK,
        deck1=DECK if side else cards,
        deck0_form_availability=forms if side else FORMS,
        deck1_form_availability=FORMS if side else forms,
        level_cap=16,
        minimum_card_level=16,
        king_tower_level=16,
        seed=seed,
    )


def match_digest(seed, side, opponent, *, phone_timing=None):
    data = _Fl16OfflineBackend._fixture(match_config(seed, side, opponent, phone_timing=phone_timing))
    return hashlib.sha256(data.encode()).hexdigest()


class TeacherDraws:
    """复现 RecurrentPolicySession 每个 rndSeed 对应的 java.util.Random.nextFloat。"""

    def __init__(self, seeds):
        self.states = np.asarray(seeds, dtype=np.uint64) ^ 0x5DEECE66D

    def take(self, indices):
        states = self.states[indices]
        draws = np.empty((len(indices), 8), np.float32)
        for i in range(8):
            states = (states * 0x5DEECE66D + 11) & ((1 << 48) - 1)
            draws[:, i] = states >> 24
        self.states[indices] = states
        return draws * np.float32(2**-24)


def win_summary(games):
    n = len(games)
    wins = sum(row["result"] == "win" for row in games)
    losses = sum(row["result"] == "loss" for row in games)
    p = wins / n
    z = 1.959963984540054
    center = wins + z**2 / 2
    radius = z * math.sqrt(n * p * (1 - p) + z**2 / 4)
    return {
        "games": n,
        "wins": wins,
        "draws": n - wins - losses,
        "losses": losses,
        "win_rate": p,
        "wilson95": [max(0.0, (center - radius) / (n + z**2)), min(1.0, (center + radius) / (n + z**2))],
    }


def score_summary(rows):
    """按父权重、对手卡组及阵营分开报告。平局留在分母里。"""

    result = {}
    for name in OPPONENTS:
        games = [r for r in rows if r["opponent"] == name]
        result[name] = dict(
            **win_summary(games),
            by_owner=[win_summary([r for r in games if r["student_owner"] == side]) for side in (0, 1)],
        )
    return result
