"""逐事件缓存因果注意力，仅对单次普通出牌的合法选项打分。"""

from collections import deque
from functools import lru_cache
import hashlib
import json
import io
import zipfile
import numpy as np
from fl_royale import hog26_deck

if __package__:
    from . import skill_policy, spell_placement
else:
    import skill_policy
    import spell_placement

CUTS = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    12,
    16,
    20,
    25,
    30,
    36,
    44,
    54,
    66,
    80,
    96,
    116,
    140,
    170,
    205,
    250,
    310,
    390,
    500,
    650,
    900,
    1300,
    2000,
]


silu = skill_policy.silu


@lru_cache(maxsize=1)
def load_weights(path, model_id):
    with zipfile.ZipFile(path) as apk:
        blob = apk.read(f"assets/firstlight/models/{model_id}/replay.npz")
        catalog = json.loads(apk.read("assets/firstlight/ai_catalog.json"))
        row = next(m for m in catalog["models"] if m["id"] == model_id)
        if (row["deck"] != "hog26"
                or hashlib.sha256(blob).hexdigest() != row["replay_asset_sha256"]):
            raise ValueError("端上权重或卡组不匹配")
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            return dict(data)


class ReplayPolicy:
    model_id = None

    def __init__(self, source):
        self.w = dict(source)
        self.cards = {int(v): i + 2 for i, v in enumerate(self.w.pop("ids"))}
        self.cache = np.empty((5, 2, 3, 288, 64), np.float32)
        self.age = np.zeros((3, 124), dtype=np.int32)
        self.last_cell = np.zeros_like(self.age)
        self.count = self.tick = self.used = 0
        self.rng = np.random.default_rng()
        self.seen = set()
        self.previous = {}
        self.pending = {}
        self.public_events = deque([(0, 0)] * 8, maxlen=8)
        self.append(0, 0, 0, 0)

    def linear(self, x, name):
        return self.w[name + ".weight"] @ x + self.w[name + ".bias"]

    def norm(self, x, name):
        x = x - x.mean()
        return x / np.sqrt((x * x).mean() + np.float32(1e-5)) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def append(self, card, side, cell, tick):
        if self.count >= 288 or tick < self.tick or tick > hog26_deck.LIMIT:
            return
        n = self.count
        fields = (card, side, cell, tick // 20, np.searchsorted(CUTS, tick - self.tick), n)
        self.encode_event(fields)
        if card >= 2:
            if side == 1:
                self.public_events.appendleft((card, tick // 20))
            # 技能不参与轮转。同一张牌重复出手时，从最近一次重新计数。
            age = self.age[side]
            age[(age > 0) & (age < 16)] += 1
            age[card] = 1
            self.last_cell[side, card] = cell
        self.count += 1
        self.tick = tick

    def encode_event(self, fields):
        n = fields[-1]
        x = sum(self.w[f"emb.{i}.weight"][v] for i, v in enumerate(fields))
        for i in range(5):
            p = f"net.{i}."
            q, k, v = self.linear(self.norm(x, p + "q.0"), p + "q.1").reshape(3, 3, 64)
            self.cache[i, :, :, n, :] = k, v
            keys, values = self.cache[i, :, :, : n + 1, :]
            scores = (keys * q[:, None, :]).sum(-1) / 8
            a = np.exp(scores - scores.max(axis=-1, keepdims=True))
            a /= a.sum(axis=-1, keepdims=True)
            x += self.linear((a[:, :, None] * values).sum(1).reshape(-1), p + "o")
            z = self.linear(self.norm(x, p + "ff.0"), p + "ff.1")
            z = 0.5 * z * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z * z * z)))
            x += self.linear(z, p + "ff.3")
        self.h = self.norm(x, "net.5")

    def observe_rotation(self, players, tick, enemy_cells=None):
        # Only cards confirmed by rotation may enter the public event history.
        events = []
        opponent = getattr(self, "opponent", None)
        rotations = []
        hand_size = None
        for player in players:
            owner = player["owner"]
            hand = {row["deckSlot"]: row["cardId"] for row in player["hand"]}
            if owner == 0 and opponent is not None:
                hand_size = len(hand) if len(hand) == len(player["hand"]) else None
                forms = {row["deckSlot"]: (row.get("cardParameter") or 0) & 15 for row in player["hand"]}
                previous_forms, self.opponent_hand_forms = self.opponent_hand_forms, forms
                if hand_size != 4:
                    self.previous.pop(owner, None)
                    continue
            if len(hand) != 4:
                continue
            old = self.previous.get(owner, {})
            self.previous[owner] = hand
            for slot in sorted(old.keys() - hand.keys()):
                raw = old[slot]
                if owner == 0 and opponent is not None:
                    rotations.append((raw, previous_forms.get(slot, 0) == 2))
                if raw not in self.cards:
                    continue
                cell = enemy_cells.pop(raw, 0) if owner == 0 and enemy_cells is not None else 0
                when = tick
                if cell:
                    self.public_enemy_cells += 1
                if owner == 1 and raw in self.pending:
                    due, x, y = self.pending.pop(raw)
                    if abs(tick-due) <= 40 and 0 <= x < 18000 and 0 <= y < 32000:
                        cell = 1 + x//1000 + 18*(y//1000)
                        # 仅在实际轮转确认后，使用本方原生回执中的执行拍。
                        if self.model_id == "hog26_tactics" and self.tick <= due <= tick:
                            when = due
                events.append((when, self.cards[raw], owner+1, cell))
        for when, card, side, cell in sorted(events, key=lambda e: e[0]):
            if side == 1 and len(rotations) > 1:
                continue
            self.append(card, side, cell, when)
        if opponent is not None:
            if len(rotations) > 1:
                self.public_events.extendleft((0, tick // 20) for _ in rotations)
            elif hand_size != 4 and opponent.hand_size == 4:
                self.public_events.clear()
                self.public_events.extend([(0, 0)] * 8)
            opponent.update(tick, rotations, hand_size)

    def observe(self, events):
        # 消费事件不带目标坐标。只使用同次部署的首个出生点估计，缺失时用空位置。
        points = {}
        plays = []
        for e in events:
            ctx = e.get("deploymentContext")
            if not ctx:
                continue
            key = (e.get("stateEpoch"), ctx["owner"], ctx["deploymentSequence"])
            if key in self.seen:
                continue
            if e["kind"] == "spawn":
                pos = e["target"].get("position")
                if pos and 0 <= pos[0] < 18000 and 0 <= pos[1] < 32000:
                    points.setdefault(key, 1 + int(pos[0] // 1000) + 18 * int(pos[1] // 1000))
            if e["kind"] == "card_play":
                plays.append((e["tick"], e["sequence"], key, ctx["playedCardGlobalId"]))
        for tick, _, key, raw in sorted(plays):
            if key not in self.seen and raw in self.cards:
                self.seen.add(key)
                self.append(self.cards[raw], key[1] + 1, points.get(key, 0), tick)

    def card_scores(self, side):
        u = self.h + self.w["s.weight"][side]
        scores = self.linear(silu(self.linear(u, "card.0")), "card.2")
        if "cycle.weight" in self.w:
            scores += self.linear(u, "cycle")[self.age[side]]
        if "deck.0.weight" in self.w:
            revealed = (self.age[side] > 0).astype(np.float32)
            scores += self.linear(silu(self.linear(revealed, "deck.0")), "deck.2")
        if "rotation.count.weight" in self.w:
            ages = self.age[side]
            seen = ages > 0
            flags = np.concatenate((seen, seen & (ages <= 4))).astype(np.float32)
            x = self.w["rotation.count.weight"][min(8, int(seen.sum()))]
            x = x + self.linear(flags, "rotation.state") + self.linear(u, "rotation.context")
            adjustment = self.linear(silu(x), "rotation.output")
            scores[2:] += adjustment[2:124] + adjustment[124:][ages[2:]]
        if side == 2 and "confidence.0.weight" in self.w:
            # 各候选牌的落点集中度由同一历史预测，不需要真实目标牌或未来坐标。
            adjustment = self.linear(silu(self.linear(u, "confidence.0")), "confidence.2")
            scores[2:] += np.clip(adjustment[2:], -.5, .25)
        return scores

    def placement_scores(self, side, card, *, hidden=None):
        context = (self.h if hidden is None else hidden) + self.w["s.weight"][side] + self.w["c.weight"][card]
        grid = self.linear(silu(self.linear(context, "other.0")), "other.2")[32:]
        previous = self.last_cell[side, card]
        if previous and "placement.cell.weight" in self.w:
            gate = self.linear(context, "placement.context")
            memory = self.w["placement.cell.weight"][previous] / (1 + np.exp(-np.clip(gate, -60, 60)))
            grid += self.w["placement.grid.weight"] @ memory
            grid[previous - 1] += self.linear(context, "placement.repeat")[0]
        return grid

    def observe_board(self, raw):
        tick, own = raw["tick"], raw["players"][1]
        if (not raw["ok"] or raw["truncated"] or raw.get("tickStable") is False
                or own["owner"] != 1 or not 0 <= own["elixirRaw"] <= 100000):
            raise ValueError("原生观测、阵营或圣水不符")
        if not hog26_deck.FIRST <= tick < hog26_deck.LIMIT:
            return None
        hand = [0] * 4
        for row in own["hand"]:
            hand[row["handIndex"]] = self.cards.get(row["cardId"], 0)
        return (tick, tick - self.tick, *hand)

    def scores(self, board, elixir_raw, cards):
        gate = self.linear(np.append(self.h, np.float32(elixir_raw / 100000)), "gate")[0]
        return gate, self.card_scores(2)[cards], None

    def grid(self, z, card):
        return self.placement_scores(2, card).reshape(32, 18)

    def draw(self, scores):
        return int(np.argmax(scores + self.rng.gumbel(size=scores.shape)))

    def decide(self, adapter, board, elixir_raw):
        wait = dict(gate=0, micro_action_count=0, candidate_index=[-1, -1], candidate_uid=[-1, -1],
                    target_cell=[-1, -1], delay_offset_bin=[-1, -1])
        if board is None or self.count >= 288:
            return wait
        candidates = adapter.batch.candidates
        choices = []
        for j in range(candidates.mask.shape[1]):
            if not bool(candidates.mask[0, j]) or int(candidates.variant[0, j]) != 0:
                continue
            cost = float(candidates.cost[0, j])
            if cost > min(elixir_raw/10000, float(candidates.elixir[0])) + 1e-6:
                continue
            if not bool(candidates.placement[0, j].any()):
                continue
            raw = adapter.tensorizer.catalog.raw_card_id(int(candidates.visible_card_vocab_id[0, j]))
            card = self.cards.get(raw)
            if card is not None and card in board[2:6]:
                choices.append((card, j))
        if not choices:
            return wait
        gate, logits, z = self.scores(board, elixir_raw, [c for c, _ in choices])
        if self.rng.random() >= 1 / (1 + np.exp(-np.clip(gate, -60, 60))):
            return wait
        card, j = choices[self.draw(logits)]
        grid = self.grid(z, card)
        view = adapter.tensorizer.perspective
        if view.flip_y:
            grid = grid[::-1]
        if view.flip_x:
            grid = grid[:, ::-1]
        legal = np.asarray(candidates.placement[0, j], dtype=bool).reshape(32, 18)
        cell = self.draw(np.where(legal, grid, -np.inf))
        self.used += 1
        return dict(gate=1, micro_action_count=1, candidate_index=[j, -1],
                    candidate_uid=[int(candidates.uid[0, j]), -1], target_cell=[cell, -1], delay_offset_bin=[0, -1])


_legal_masks = {}


@lru_cache(maxsize=32)
def wait_action(owner, ticks):
    # 空等待不含动作编号或时间戳，ActionV1 和空元数据均不可变。
    from native_runner.contracts import ActionV1
    return ActionV1.wait(owner, ticks=ticks)


def _legal_mask(entry):
    from native_runner.contracts import FrozenMapping
    # 保留不可变原件，避免对象地址复用命中另一张牌的掩码。
    frozen = isinstance(entry, FrozenMapping)
    key = id(entry)
    if frozen:
        hit = _legal_masks.get(key)
        if hit is not None and hit[0] is entry:
            return hit[1]
    rows = entry["row_major"]
    if len(rows) != 32 or any(len(row) != 18 for row in rows):
        raise ValueError("速猪合法格形状异常")
    legal = np.asarray(rows, bool).reshape(-1)
    if not legal.any():
        raise ValueError("速猪没有合法格")
    if not frozen:
        return legal
    legal.setflags(write=False)
    if len(_legal_masks) >= 4096:
        _legal_masks.clear()
    _legal_masks[key] = (entry, legal)
    return legal


def legal_options(obs, board, student, mana):
    """校验同拍手牌、形态和费用，返回世界坐标下的合法格。"""
    options = {}
    seen = set()
    for slot, active in enumerate(obs.action_mask.hand_slots):
        if not active:
            continue
        entry = obs.action_mask.placement_masks[str(slot)]
        base = entry["visible_card_id"]
        card = student.cards[base]
        legal = _legal_mask(entry)
        if (card != board[2 + slot] or card in seen or entry["effective_card_id"] != base
                or entry["form_code"] not in (0, student.equipped[base])):
            raise ValueError("速猪手牌、形态或合法格与原生观测冲突")
        seen.add(card)
        if entry["effective_cost"] * 10000 <= mana:
            options[slot] = card, legal
    return options


class Hog26Policy(ReplayPolicy):
    """与 FL16 训练场的 1 方视角一致。只将合法性过滤与动作解码交给端上适配器。"""

    model_id = "hog26_tactics"
    deck = hog26_deck.DECK
    equipped = dict(zip(deck, hog26_deck.FORMS, strict=True))
    towers = ((1, 9000, 29000), (1, 3500, 25500), (1, 14500, 25500),
              (0, 9000, 3000), (0, 3500, 6500), (0, 14500, 6500))

    @classmethod
    def load(cls, path):
        weights = load_weights(path, cls.model_id)
        if ("gate.weight" not in weights or weights["gate.weight"].shape != (1, 193)
                or "gate.bias" not in weights or weights["gate.bias"].shape != (1,)):
            raise ValueError("端上模型缺少已训练的出牌门")
        from local_cards import CARDS
        from native_runner.timeline import load_game_mode_timeline

        policy = cls(weights)
        policy.enable_opponent_tracking(CARDS, load_game_mode_timeline(72000006).timeline)
        return policy

    def __init__(self, source):
        if "tactics.spatial.weight" not in source or "tactics.history.weight" in source:
            raise ValueError("速猪只接受纯神经网络权重；旧人工校准策略仅用于历史复核")
        super().__init__(source)
        self.skills = "forms.decision.weight" in self.w
        self.expanded = skill_policy.has_residuals(self.w)
        if self.expanded and not self.skills:
            raise ValueError("扩容分支缺少基础策略")
        self.bound = {}
        self.frame_ticks = hog26_deck.STRIDE
        self.forces = deque()
        self.last_frame = None
        self.enemy_object_ids = None
        self.enemy_recent_cells = {}
        self.public_enemy_cells = 0
        self.opponent = None
        self.spell_cards = {self.cards[spell]: spell for spell in spell_placement.SPELLS if spell in self.cards}
        self.spell_quality = None
        if not {"tactics.pace.0.weight", "tactics.board_norm.weight", "tactics.events.weight",
                "tactics.towers.life.0.weight"}.issubset(self.w):
            raise ValueError("终极冠军时机与局势权重不完整")
        if self.w["tactics.action.weight"].shape != (126, 64) or self.w["gate.weight"].shape != (1, 193):
            raise ValueError("缺少完整局势策略")

    def enable_opponent_tracking(self, card_table, timeline):
        if __package__:
            from .opponent_tracking import OpponentTracker
        else:
            from opponent_tracking import OpponentTracker

        self.opponent = OpponentTracker(self.cards, card_table, timeline)
        self.opponent_hand_forms = {}

    def _visible_enemy_deployments(self, objects, tick):
        """Match public spawns to a burned hand slot; unknown/ambiguous cells stay zero."""
        observed_ids = set()
        current = {}
        for obj in objects:
            if obj.get("null") or obj.get("owner") != 0:
                continue
            oid = obj.get("nativeObjectId")
            if type(oid) is not int or oid <= 0:
                continue
            observed_ids.add(oid)
            if (self.enemy_object_ids is None or oid in self.enemy_object_ids
                    or obj.get("visibilityState", "visible") != "visible"
                    or obj.get("invisibleCount", 0) or obj.get("hidden") is True):
                continue
            card = obj.get("cardId")
            x, y = obj.get("x"), obj.get("y")
            if (card not in self.cards or (obj.get("hp") or 0) <= 0 or (obj.get("maxHp") or 0) <= 0
                    or type(x) is not int or type(y) is not int or not (0 <= x < 18000 and 0 <= y < 32000)):
                continue
            # Public field positions are in human/owner-0 orientation.
            # Training uses the exact same 180-degree transform for the AI's view.
            current.setdefault(card, set()).add(576 - (x // 1000 + 18 * (y // 1000)))
        if self.enemy_object_ids is None:
            self.enemy_object_ids = observed_ids
        else:
            self.enemy_object_ids.update(observed_ids)
        self.enemy_recent_cells = {card: (when, cells) for card, (when, cells) in self.enemy_recent_cells.items()
                                   if tick - when <= 5}
        for card, cells in current.items():
            old = self.enemy_recent_cells.get(card)
            self.enemy_recent_cells[card] = (tick, cells if old is None else cells | old[1])
        return {card: next(iter(cells)) for card, (_, cells) in self.enemy_recent_cells.items() if len(cells) == 1}

    def observe_board(self, raw):
        tick = raw["tick"]
        if (not raw["ok"] or raw["truncated"] or raw["count"] != len(raw["objects"])
                or raw.get("tickStable") is False or self.last_frame is not None and tick != self.last_frame + self.frame_ticks):
            raise ValueError("原生观测不完整或拍号不连续")
        self.last_frame = tick
        hp = [0] * 6
        forces = [0] * 32
        seen = set()
        for obj in raw["objects"]:
            if obj.get("null"):
                continue
            owner, x, y = obj["owner"], obj["x"], obj["y"]
            key = (owner, x, y)
            if obj["cardId"] == -1 and key in self.towers:
                i = self.towers.index(key)
                identity = (obj["nativeObjectId"], obj["maxHp"])
                if (i in seen or not identity[0] or not identity[1] or obj["hp"] is None
                        or self.bound.setdefault(i, identity) != identity):
                    raise ValueError("塔身份或血量证据冲突")
                hp[i] = max(0, obj["hp"])
                seen.add(i)
            elif owner in (0, 1) and (obj["hp"] or 0) > 0 and (obj["maxHp"] or 0) > 0:
                region = (owner != 1) * 8 + (x >= 9000) * 4 + min(3, max(0, y // 8000))
                forces[2 * region] += 1
                forces[2 * region + 1] += obj["hp"]
        crowns = [3 if not hp[k] else int(not hp[k+1]) + int(not hp[k+2]) for k in (0, 3)]
        if len(self.bound) != 6 or crowns != raw["crownsRaw"]:
            raise ValueError("缺少六塔初始记录或皇冠与塔血矛盾")
        own = raw["players"][1]
        if (own["owner"] != 1 or not 0 <= own["elixirRaw"] <= 100000
                or tuple(row["cardId"] for row in own["deck"]) != self.deck):
            raise ValueError("速猪卡组、阵营或圣水不符")
        public_cells = self._visible_enemy_deployments(raw["objects"], tick)
        eligible = set(public_cells)
        self.observe_rotation(raw["players"], tick, public_cells)
        for card in eligible - public_cells.keys():
            self.enemy_recent_cells.pop(card, None)
        if not hog26_deck.FIRST <= tick < hog26_deck.LIMIT:
            return None
        if self.skills:
            self.extra, self.source = skill_policy.features(raw, self.cards, self.deck, self.towers)
        # 端上、奖励训练与示范采集均按原生时间回看三秒。
        self.forces.append((tick, forces))
        while len(self.forces) > 1 and self.forces[1][0] <= tick - 60:
            self.forces.popleft()
        hand = [0] * 4
        for row in own["hand"]:
            hand[row["handIndex"]] = self.cards[row["cardId"]]
        maximum = [self.bound[i][1] for i in range(6)]
        return np.asarray([tick, tick-self.tick, *hand, *hp, *maximum, *forces, *self.forces[0][1]], np.int32)

    def sample_joint(self, scores, context):
        """训练子类复用这次采样及其局面向量，落点采样单独处理。"""
        return self.draw(scores)

    def joint_scores(self, board, extra, cards, mana):
        gate, logits, z = self.scores(board, mana, cards)
        joint, context, hand = skill_policy.scores(self, board, extra, cards, gate, logits, z)
        return joint, context, (z, hand)

    def joint_grid(self, parts, context, card, slot):
        z, hand = parts
        return self.grid(z, card) + skill_policy.placement(self, context, hand, slot)

    def native_action(self, observation, board, elixir_raw, *, training=False):
        """同一策略按己方视角采样，仅在边界转换世界格与技能实体标识。"""
        from native_runner.contracts import ActionKind, ActionV1, TargetKind

        owner = observation.owner
        if owner not in (0, 1) or (not training and owner != 1) or observation.tick != self.last_frame:
            raise ValueError("速猪手牌与战场观测不同步")
        wait = wait_action(owner, self.frame_ticks)
        if board is None or self.count >= 288:
            return wait
        options = {}
        self.spell_quality = None
        for slot, (card, mask) in legal_options(observation, board, self, elixir_raw).items():
            legal = mask if owner else mask[::-1]
            raw_card = self.spell_cards.get(card)
            quality = None
            if raw_card is not None:
                quality = spell_placement.scores(observation, raw_card, legal)
                legal = quality > 0
                if not legal.any():
                    continue
            options[card] = (slot, legal, quality)
        ready = self.skills and bool(self.source)
        if training and ready:
            sources = observation.action_mask.ability_sources
            if len(sources) > 1:
                raise ValueError("英雄技能来源不唯一")
            ready = len(sources) == 1
        if not options and not ready:
            return wait
        cards = list(options)
        if self.skills:
            extra = self.extra
            if bool(extra[15]) != ready:
                extra = extra.copy()
                extra[15] = int(ready)
            joint, context, parts = self.joint_scores(board, extra, cards, elixir_raw)
            card = self.sample_joint(joint, context)
            if not card:
                return wait
            if card == 1:
                if training:
                    return ActionV1(owner=owner, kind=ActionKind.ACTIVATE_ABILITY, source_entity=sources[0],
                                    ability_id="Musketeer_hero_Ability", next_decision_ticks=self.frame_ticks)
                from native_runner.native_types import AbilityAction, NATIVE_OBJECT_ID_ENTITY_KEY_TAG
                return AbilityAction(1, NATIVE_OBJECT_ID_ENTITY_KEY_TAG, self.source)
        else:
            gate, logits, z = self.scores(board, elixir_raw, cards)
            if self.rng.random() >= 1 / (1 + np.exp(-np.clip(gate, -60, 60))):
                return wait
            card = cards[self.draw(logits)]
        slot, legal, self.spell_quality = options[card]
        grid = self.joint_grid(parts, context, card, slot) if self.skills else self.grid(z, card)
        cell = self.draw(self.placement_logits(grid, legal))
        if owner == 0:
            cell = 575 - cell
        self.used += 1
        return ActionV1(owner=owner, kind=ActionKind.PLAY_CARD, hand_slot=slot,
                        target_kind=TargetKind.GRID, target_grid=(cell % 18, cell // 18),
                        next_decision_ticks=self.frame_ticks)

    def placement_logits(self, grid, legal):
        scores = grid.reshape(-1)
        if self.spell_quality is not None:
            scores = scores + np.log1p(self.spell_quality)
        return np.where(legal, scores, -np.inf)

    def tower_scores(self, b, cards):
        hp = b[6:12]
        lives = np.stack((hp / np.maximum(b[12:18], 1), np.log1p(hp), 1 / (1 + hp)), 1)
        towers = np.concatenate([
            self.linear(silu(self.linear(life, "tactics.towers.life.0")), "tactics.towers.life.2")
            for life in lives
        ])
        mask = np.zeros(124, np.float32)
        mask[cards] = 1
        fused = silu(self.linear(np.concatenate((towers, mask)), "tactics.towers.fuse.0"))
        return silu(self.linear(fused, "tactics.towers.fuse.2"))

    def board_features(self, board, b):
        hand = self.w["tactics.hand.weight"][board[2:6]].sum(0)
        return (hand, b[6:12]/4000, b[6:12]/np.maximum(b[12:18], 1),
                np.log1p(b[18::2]), np.log1p(b[19::2]/1000))

    def event_features(self):
        events = np.asarray(self.public_events)
        return self.w["tactics.events.weight"][events[:, 0]].ravel(), events[:, 1]

    def scores(self, board, elixir_raw, cards):
        # 训练中圣水按满槽归一化，塔血同时提供绝对和相对尺度。
        b = board.astype(np.float32)
        board_parts = self.board_features(board, b)
        clock = np.asarray([b[0]/6000, np.log1p(b[1])/5], np.float32)
        sequence = "tactics.events.weight" in self.w
        if sequence:
            history, seconds = self.event_features()
            elapsed = np.maximum(b[0] / 20 - seconds, 0).astype(np.float32)
            source = np.concatenate((history, np.log1p(elapsed), clock))
        else:
            source = np.concatenate((self.h, clock))
        scout = silu(self.norm(self.linear(source, "tactics.scout.0"), "tactics.scout.1"))
        if sequence:
            scout = silu(self.norm(self.linear(scout, "tactics.scout.3"), "tactics.scout.4"))
        pred = self.linear(scout, "tactics.predict").reshape(7, 124)
        prob = np.exp(pred - pred.max(axis=1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        if self.opponent is not None:
            prob = self.opponent.condition(prob)
        belief = self.linear(prob.ravel(), "tactics.belief")
        features = np.concatenate((clock, [elixir_raw/100000], *board_parts, scout, belief)).astype(np.float32)
        hidden = silu(self.norm(self.linear(features, "tactics.encode.0"), "tactics.encode.1"))
        z = silu(self.linear(hidden, "tactics.encode.3"))
        if "tactics.towers.life.0.weight" in self.w:
            z += self.tower_scores(b, cards)
        z = self.norm(z, "tactics.board_norm")
        output = self.linear(z, "tactics.action")
        gate = self.linear(np.append(self.h, np.float32(elixir_raw/100000)), "gate")[0]
        logits = output[2:][cards]
        pace = silu(self.linear(np.concatenate((self.h, clock)), "tactics.pace.0"))
        gate += self.linear(pace, "tactics.pace.2")[0]
        logits += self.card_scores(2)[cards]
        return gate + output[0], logits, z

    def grid(self, z, card, *, hidden=None):
        x = np.concatenate((z, self.w["tactics.card.weight"][card]))
        delta = self.linear(silu(self.linear(x, "tactics.place.0")), "tactics.place.2")
        grid = self.w["tactics.spatial.weight"][card] + delta
        grid += self.placement_scores(2, card, hidden=hidden)
        return grid.reshape(32, 18)
