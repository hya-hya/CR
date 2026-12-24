"""从原生时钟和已确认的普通出牌维护公开牌序及圣水上界。"""

from collections import deque
from functools import lru_cache
from math import ceil

import numpy as np

from native_runner.native_types import FIRST_PLAYABLE_TICK


HORIZONS = (20, 60, 120)
CAPACITY = 100_000
COLLECTOR = 27000007
# 镜像费用依赖上一张牌。灵魂女皇可消耗圣水或使用另一种资源。
# 无法从普通轮转确认实际花费时，只扣已知的最低费用。
MIN_COST = {28000006: 1, 28000025: 0}


@lru_cache(maxsize=1)
def _clock(timeline):
    rates = [np.full(rate.length_ticks, ceil(rate.raw_per_tick), dtype=np.int64)
             for rate in timeline.elixir_rates]
    rates.append(np.full(HORIZONS[-1], rates[-1][-1], dtype=np.int64))
    return np.concatenate(([0], np.concatenate(rates).cumsum()))


class OpponentTracker:
    def __init__(self, vocabulary, card_table, timeline):
        self.vocabulary = vocabulary
        self.card_cost = {card: MIN_COST.get(card, int(row["cost"])) for card, row in card_table.items()}
        self.costs = np.zeros(2 + len(vocabulary), dtype=np.int64)
        for card, index in vocabulary.items():
            self.costs[index] = self.card_cost.get(card, 0) * 10_000
        self.champions = {card for card, row in card_table.items() if row.get("champion")}
        self.timeline = timeline
        self.clock = _clock(timeline)
        self.recent = deque(maxlen=4)
        self.revealed = set()
        self.cycling = {}
        self.hand_size = None
        self.tick = None
        self.complete = False
        self.unknown_income = False
        self.upper_raw = CAPACITY

    @property
    def unseen(self):
        return max(0, 8 - len(self.revealed)) if self.complete else None

    def _at(self, tick):
        end = len(self.clock) - 1
        return int(self.clock[min(tick, end)]) + max(0, tick - end) * ceil(self.timeline.elixir_rates[-1].raw_per_tick)

    def update(self, tick, rotations, hand_size):
        """每拍窗口只消费轮转带来的已亮牌。多张同窗时保留牌名与花费，顺序用未知占位。"""
        if self.tick is None:
            self.complete = tick < FIRST_PLAYABLE_TICK
            self.unknown_income = not self.complete
            if self.complete:
                self.upper_raw = min(CAPACITY, round(self.timeline.starting_elixir * 10_000) + self._at(tick))
            self.tick = tick
        if tick < self.tick:
            raise ValueError("对手账本拍号倒退")

        if hand_size != 4 and (self.hand_size == 4 or tick >= FIRST_PLAYABLE_TICK):
            self.complete = False
            self.unknown_income = True
            self.recent.clear()
            self.cycling.clear()
        self.hand_size = hand_size
        spent = sum(self.card_cost.get(card, 0) for card, _ in rotations) * 10_000
        if rotations:
            self.revealed.update(card for card, _ in rotations)
            if len(self.revealed) > 8:
                self.complete = False
                self.unknown_income = True
            self.unknown_income |= any(card == COLLECTOR for card, _ in rotations)
            self.cycling = {card: left - len(rotations) for card, left in self.cycling.items()
                            if left > len(rotations)}
            for card, special in rotations:
                # 英雄和冠军可能影响回手。普通牌只确认最少还需轮转的张数。
                if not special and card not in self.champions and len(rotations) < 4:
                    self.cycling[card] = 4 - len(rotations)
                self.recent.appendleft(self.vocabulary.get(card, 0) if len(rotations) == 1 else 0)
        if self.unknown_income:
            self.upper_raw = CAPACITY
        else:
            # 在采样窗口最早边界扣水，避免漏算后续回水或满槽溢出后的余额。
            self.upper_raw = min(CAPACITY, max(0, self.upper_raw - spent) + self._at(tick) - self._at(self.tick))
        self.tick = tick

    def condition(self, probabilities):
        """将固定账本送进已训练的四个记牌位和三个首牌预判位。"""
        result = probabilities.copy()
        for i, card in enumerate(self.recent):
            if card:
                result[i, :] = 0
                result[i, card] = 1

        revealed = np.zeros(len(self.costs), dtype=bool)
        for card in self.revealed:
            if card in self.vocabulary:
                revealed[self.vocabulary[card]] = True
        unseen = self.unseen
        eligible = np.ones(len(self.costs), dtype=bool)
        eligible[1] = False  # 首张普通牌的预测位不包含技能。
        if unseen == 0:
            eligible[2:] = revealed[2:]
        for card in self.cycling:
            if card in self.vocabulary:
                eligible[self.vocabulary[card]] = False

        # 原评分保留神经网络的时间及牌种偏好。把轮转未到或尚未攒够费用
        # 的窗口份额归入等待，再使用训练过的 belief 投影影响本方决策。
        if self.tick is not None:
            start = self._at(self.tick)
            targets = start + np.maximum(self.costs - self.upper_raw, 0)
            waits = np.maximum(1, np.searchsorted(self.clock, targets) - self.tick)
            for row, horizon in zip(result[4:], HORIZONS, strict=True):
                available = eligible * (np.maximum(0, horizon + 1 - waits) / horizon)
                row[0] += np.dot(row[1:], 1 - available[1:])
                row[1:] *= available[1:]
                if unseen is not None and 0 < unseen < 8:
                    # 剩余未知卡槽只影响候选牌之间的相对概率。
                    mass = row[2:].sum()
                    row[2:] *= np.where(revealed[2:], 1., unseen / 8)
                    if mass:
                        row[2:] *= mass / row[2:].sum()
        return result

    def summary(self):
        return dict(hand_size=self.hand_size, unseen=self.unseen, revealed=len(self.revealed),
                    cycling=self.cycling, elixir_upper=round(self.upper_raw / 10_000, 4))
