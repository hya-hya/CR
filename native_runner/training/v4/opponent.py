"""速猪模仿学习的对手监督。私有内存和未来观测只产生标签，不进入策略输入。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import training_core
from .catalog import FIRST_REAL_CARD_VOCAB_ID
from .config import CARD_RUNTIME_FEATURE_NAMES, MATCH_SCALAR_NAMES
from .forecast import HORIZONS
from .tensors import TimeMajorRecords

_UPPER = MATCH_SCALAR_NAMES.index("enemy_elixir_upper_over_10")
_WIDTH = MATCH_SCALAR_NAMES.index("enemy_elixir_uncertainty_over_10")
_DISTANCE = CARD_RUNTIME_FEATURE_NAMES.index("public_cycle_distance_over_4")
_AVAILABLE = CARD_RUNTIME_FEATURE_NAMES.index("public_availability_over_3")
_KNOWN = CARD_RUNTIME_FEATURE_NAMES.index("public_initial_state_known")


class OpponentHead(nn.Module):
    """按全词表估计未亮牌的可能性，再结合每张已亮牌的当前公开特征调整分数。"""

    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.base = nn.Linear(cfg.lstm_hidden_dim, 1 + (5 + len(HORIZONS)) * vocab_size)
        self.query = nn.Linear(cfg.lstm_hidden_dim, 64)
        self.card = nn.Linear(cfg.token_dim, 64, bias=False)
        self.adjust = nn.Linear(64, 5 + len(HORIZONS))

    def forward(self, state, enemy, ids, mask):
        base = self.base(state)
        scores = self.adjust(F.silu(self.query(state)[:, None] + self.card(enemy)))
        scores = scores * (mask & (ids >= FIRST_REAL_CARD_VOCAB_ID)).unsqueeze(-1)
        # 牌序按牌存放，出牌按时间窗存放。未知汇总行不能改动等待和出牌的分数。
        elixir, cycle, play = base.split((1, 5 * self.vocab_size, len(HORIZONS) * self.vocab_size), -1)
        cycle = cycle.view(-1, self.vocab_size, 5)
        play = play.view(-1, len(HORIZONS), self.vocab_size)
        cycle = cycle.scatter_add(1, ids.unsqueeze(-1).expand(-1, -1, 5), scores[..., :5])
        play = play.scatter_add(2, ids.unsqueeze(1).expand(-1, len(HORIZONS), -1), scores[..., 5:].transpose(1, 2))
        return torch.cat((elixir, cycle.flatten(1), play.flatten(1)), 1)


def memory_row(raw, enemy, deck, catalog, tick):
    """原始世界坐标下的对手圣水、四张手牌、从队首到队尾的四张牌。缺证保留 -1。"""
    players = [
        p
        for p in raw.get("players") or ()
        if isinstance(p, Mapping) and type(p.get("owner")) is int and p["owner"] == enemy
    ]
    row = [-1] * 9
    if raw.get("ok") is False or raw.get("tickStable") is not True or raw.get("tick") != tick or len(players) != 1:
        return row
    player = players[0]
    mana = player.get("elixirRaw")
    if type(mana) is int and 0 <= mana <= 100000:
        row[0] = mana
    if len(deck) != 8:
        return row
    native = player.get("deck") or ()
    if len(native) != 8 or any(
        not isinstance(item, Mapping)
        or item.get("deckSlot") != i
        or (item.get("cardId") in deck and item["cardId"] != deck[i])
        for i, item in enumerate(native)
    ):
        return row
    slots = []
    for name, index in (("hand", "handIndex"), ("cycle", "cycleIndex")):
        group = player.get(name) or ()
        if len(group) != 4:
            return row
        order = [-1] * 4
        for item in group:
            if not isinstance(item, Mapping):
                return row
            i, slot = item.get(index), item.get("deckSlot")
            if type(i) is not int or not 0 <= i < 4 or type(slot) is not int or not 0 <= slot < 8:
                return row
            cid = item.get("cardId")
            if type(cid) is not int or cid <= 0 or cid not in (deck[slot], native[slot].get("cardId")):
                return row
            if cid in deck and cid != deck[slot]:
                return row
            order[i] = slot
        slots.extend(order)
    if sorted(slots) != list(range(8)):
        return row
    # 进化形态沿用卡组槽位对应的基础牌。
    ids = [catalog.vocab_id(deck[i]) for i in slots]
    if min(ids) >= FIRST_REAL_CARD_VOCAB_ID and len(set(ids)) == 8:
        row[1:] = ids
    return row


class OpponentTargets(NamedTuple):
    elixir: Tensor
    cards: Tensor
    distance: Tensor
    future: Tensor


def _public_state(obs):
    upper = obs.match_scalars[:, _UPPER].float()
    width = obs.match_scalars[:, _WIDTH].float()
    known = (width >= 0) & (width <= upper) & (upper <= 1) & (width < 1)
    mana = (10 * upper).masked_fill(~known, -1)
    cards = obs.opponent_cards
    ids = cards.card_vocab_id[:, :8]
    features = cards.runtime_features[:, :8].float()
    active = cards.mask[:, :8] & (ids >= FIRST_REAL_CARD_VOCAB_ID)
    distance = features[..., _DISTANCE] * 4
    # 公开跟踪器的可用状态为 1，轮转中为 2。距离为零也必须有明确的可用证据。
    availability = features[..., _AVAILABLE] * 3
    ok = (features[..., _KNOWN] == 1) & (distance == distance.round()) & (distance >= 0) & (distance <= 4)
    ok &= (availability - (1 + (distance > 0).long())).abs() < 0.002
    return mana, ids.masked_fill(~active, -1), distance.long().masked_fill(~(active & ok), -1)


def _transitions(mana, ids, distance, costs):
    """逐轨迹核对相邻两帧。牌按词表身份匹配，亮出新牌时旧行会重排。"""
    prev, curr = ids[:-1], ids[1:]
    before, after = distance[:-1], distance[1:]
    match = (prev.unsqueeze(-1) == curr.unsqueeze(-2)) & (prev.unsqueeze(-1) >= FIRST_REAL_CARD_VOCAB_ID)
    # 原有的牌不能消失。新出现或从可用状态进入队尾的牌，必须恰好有一张。
    kept = (match.sum(-1) == (prev >= 0).long()).all(-1)
    old = ((before + 1).unsqueeze(-1) * match).sum(-2) - 1
    active = curr >= 0
    moved = active & (after == 4) & (old <= 0)
    expected = torch.where(moved, 4, (old - 1).clamp_min(0))
    rotation = (~active | (((old >= 0) | moved) & (after == expected))).all(-1)
    played = (curr * moved).sum(-1)
    price = costs[played.clamp(0, len(costs) - 1)]
    drop = mana[:-1] - mana[1:]
    # 一个五拍决策窗最多自然恢复约 0.27 费，另留半精度舍入余量。
    paid = (price > 0) & (drop >= price - 0.40) & (drop <= price + 0.06)
    play = (moved.sum(-1) == 1) & rotation & paid
    same = ((~active) | ((old >= 0) & (after == old))).all(-1)
    wait = same & (drop <= 0) & (drop >= -0.30)
    valid = kept & (mana[:-1] >= 0) & (mana[1:] >= 0)
    return torch.where(valid & play, played, torch.where(valid & wait, 0, -1))


def opponent_targets(sequence, horizons, costs) -> OpponentTargets:
    """按当前决策步预测状态及随后 1、3、6 秒内第一次可核实的出牌。"""
    if not sequence.natural_time:
        raise ValueError("对手监督需要自然时间轨迹")
    t, n = sequence.valid_mask.shape
    if sequence.opponent_memory is not None:
        raw = sequence.opponent_memory.reshape(-1, 9)
        mana = raw[:, 0].float() / 10000
        mana = mana.masked_fill((mana < 0) | (mana > 10), -1)
        ids = raw[:, 1:]
        distance = ids.new_tensor([0, 0, 0, 0, 1, 2, 3, 4]).expand_as(ids)
    else:
        if isinstance(sequence.observations, TimeMajorRecords):
            mana, ids, distance = _public_state(sequence.observations.flat)
        else:
            rows = [_public_state(obs) for obs in sequence.observations]
            mana, ids, distance = (torch.cat(values) for values in zip(*rows, strict=True))
    valid = sequence.valid_mask
    if training_core.training_ops is not None:
        return OpponentTargets(*training_core.training_ops.opponent_targets(
            mana, ids, distance, valid, sequence.episode_start, costs, horizons, FIRST_REAL_CARD_VOCAB_ID,
            sequence.opponent_memory is not None,
        ))
    real = (ids >= FIRST_REAL_CARD_VOCAB_ID) & (ids < len(costs))
    same = ids.unsqueeze(-1) == ids.unsqueeze(-2)
    unique = ((same.sum(-1) == 1) | ~real).all(-1)
    sound = unique & ((ids == -1) | (real & (distance >= 0))).all(-1)
    if sequence.opponent_memory is not None:
        sound &= real.all(-1)
    else:
        # 历史跟踪器可能把一次部署的多个实体记为多次轮转。拒绝超过四张在手、
        # 或两张牌声称占据同一个队列位置的帧，也不从这些帧推断等待或出牌。
        sound &= (distance == 0).sum(-1) <= 4
        slots = torch.arange(1, 5, device=ids.device)
        sound &= ((distance.unsqueeze(-1) == slots).sum(1) <= 1).all(-1)
        mana = mana.masked_fill(~sound, -1)
    trusted = valid & sound.view(t, n)
    distance = distance.masked_fill(~(trusted.reshape(-1, 1) & real), -1)
    mana = mana.masked_fill(~valid.flatten(), -1)
    events = _transitions(mana.view(t, n), ids.view(t, n, 8), distance.view(t, n, 8), costs)
    edges = trusted[1:] & trusted[:-1] & ~sequence.episode_start[1:]
    # 每行代表从当前帧到下一帧的变化。断档、新局和时间块末端均阻断向前回溯。
    events = torch.cat((events.masked_fill(~edges, -1), ids.new_full((1, n), -1)))
    now = torch.arange(t, device=ids.device)[:, None]
    stop = torch.where(events != 0, now, t)
    first = torch.cummin(stop.flip(0), 0).values.flip(0)
    future = torch.where((first - now).unsqueeze(-1) >= horizons, 0, events.gather(0, first).unsqueeze(-1))
    return OpponentTargets(mana, ids.clamp(0, len(costs) - 1), distance, future.flatten(0, 1))


def _predictions(logits, targets):
    flat = logits.flatten(0, -2).float()
    vocab = (flat.shape[1] - 1) // (5 + len(HORIZONS))
    elixir, cycle, play = flat.split((1, 5 * vocab, len(HORIZONS) * vocab), 1)
    # 模型先为整个词表输出距离，再按标签取行。隐藏牌的身份不会进入编码器。
    cycle = cycle.view(-1, vocab, 5).gather(1, targets.cards.clamp_min(0).unsqueeze(-1).expand(-1, -1, 5))
    play = play.view(-1, len(HORIZONS), vocab)
    # 词表的两个保留位分别用作等待、出牌的二分类。实际牌名只在出牌条件下归一化。
    return elixir[:, 0].sigmoid() * 10, cycle, play[..., :2], play[..., FIRST_REAL_CARD_VOCAB_ID:]


def opponent_losses(logits, targets):
    mana, cycle, timing, play = _predictions(logits, targets)
    if training_core.training_ops is not None:
        return training_core.training_ops.opponent_losses(
            mana, cycle, timing, play, targets.elixir, targets.distance, targets.future, FIRST_REAL_CARD_VOCAB_ID
        )
    valid = targets.elixir >= 0
    error = F.smooth_l1_loss(mana, targets.elixir, reduction="none")
    elixir_loss = error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    distance = targets.distance.flatten()
    cycle_loss = F.cross_entropy(cycle.flatten(0, 1), distance, ignore_index=-1, reduction="sum")
    cycle_loss = cycle_loss / (distance >= 0).sum().clamp_min(1)
    future = targets.future.flatten()
    gate = future.clamp_max(1)
    card = (future - FIRST_REAL_CARD_VOCAB_ID).clamp_min(-1)
    timing_loss = F.cross_entropy(timing.flatten(0, 1), gate, ignore_index=-1, reduction="sum")
    card_loss = F.cross_entropy(play.flatten(0, 1), card, ignore_index=-1, reduction="sum")
    return torch.stack(
        (
            elixir_loss,
            cycle_loss,
            timing_loss / (gate >= 0).sum().clamp_min(1),
            card_loss / (card >= 0).sum().clamp_min(1),
        )
    )


def opponent_sums(logits, targets):
    """分开统计有出牌时能否猜中卡，以及包含等待在内的出牌时机。"""
    mana, cycle, timing, play = _predictions(logits, targets)
    known = targets.future >= 0
    act = targets.future > 0
    predicted_act = timing.argmax(-1).bool()
    correct = (play.argmax(-1) + FIRST_REAL_CARD_VOCAB_ID == targets.future) & act
    return torch.stack(
        (
            (mana - targets.elixir).abs().masked_fill(targets.elixir < 0, 0).sum(),
            (targets.elixir >= 0).sum(),
            (cycle.argmax(-1) == targets.distance).sum(),
            (targets.distance >= 0).sum(),
            ((predicted_act == act) & known).sum(),
            known.sum(),
            correct.sum(),
            act.sum(),
            (predicted_act & act).sum(),
            act.sum(),
            (predicted_act & correct).sum(),
            act.sum(),
        )
    ).double()


def opponent_metrics(sums):
    result = {}
    for source, values in zip(("public", "memory"), sums.tolist(), strict=True):
        if not any(values[1::2]):
            continue
        names = (
            "elixir_mae",
            "cycle_accuracy",
            "play_timing_accuracy",
            "play_card_accuracy",
            "play_recall",
            "play_joint_recall",
        )
        for key, total, count in zip(names, values[::2], values[1::2], strict=True):
            name = f"opponent_{source}_{key}"
            result[name] = total / count if count else None
            result[name + "_count"] = int(count)
    return result
