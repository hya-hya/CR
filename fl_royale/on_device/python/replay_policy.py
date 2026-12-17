"""逐事件缓存因果注意力，仅对单次普通出牌的合法选项打分。"""

from collections import deque
from functools import lru_cache
import hashlib
import json
import io
import zipfile
import numpy as np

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


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


@lru_cache(maxsize=1)
def load_weights(path, model_id):
    with zipfile.ZipFile(path) as apk:
        blob = apk.read(f"assets/firstlight/models/{model_id}/replay.npz")
        if model_id == "hog26_tactics":
            catalog = json.loads(apk.read("assets/firstlight/ai_catalog.json"))
            row = next(m for m in catalog["models"] if m["id"] == model_id)
            if row["deck"] != "hog26" or hashlib.sha256(blob).hexdigest() != row["replay_asset_sha256"]:
                raise ValueError("速猪端上权重或卡组不匹配")
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            return dict(data)


class ReplayPolicy:
    model_id = "replay252k"

    @classmethod
    def load(cls, path):
        return cls(load_weights(path, cls.model_id))

    def __init__(self, source):
        self.w = dict(source)
        self.cards = {int(v): i + 2 for i, v in enumerate(self.w.pop("ids"))}
        self.cache = np.empty((5, 2, 3, 288, 64), np.float32)
        self.age = np.zeros((3, 124), dtype=np.int32)
        self.last_cell = np.zeros_like(self.age)
        self.count = self.tick = self.used = 0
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
        if self.count >= 288 or tick < self.tick or tick > 6000:
            return
        n = self.count
        fields = (card, side, cell, tick // 20, np.searchsorted(CUTS, tick - self.tick), n)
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

    def observe_rotation(self, players, tick):
        # 16 版没有事件环，只将已离手的牌传入模型。未打出的牌不参与打分。
        events = []
        for player in players:
            owner = player["owner"]
            hand = {row["deckSlot"]: row["cardId"] for row in player["hand"]}
            if len(hand) != 4:
                continue
            old = self.previous.get(owner, {})
            self.previous[owner] = hand
            for slot in sorted(old.keys() - hand.keys()):
                raw = old[slot]
                if raw not in self.cards:
                    continue
                cell = 0
                when = tick
                if owner == 1 and raw in self.pending:
                    due, x, y = self.pending.pop(raw)
                    if abs(tick-due) <= 40 and 0 <= x < 18000 and 0 <= y < 32000:
                        cell = 1 + x//1000 + 18*(y//1000)
                        # 仅在实际轮转确认后，使用本方原生回执中的执行拍。
                        if self.model_id == "hog26_tactics" and self.tick <= due <= tick:
                            when = due
                events.append((when, self.cards[raw], owner+1, cell))
        for when, card, side, cell in sorted(events, key=lambda e: e[0]):
            self.append(card, side, cell, when)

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

    def placement_scores(self, side, card):
        context = self.h + self.w["s.weight"][side] + self.w["c.weight"][card]
        grid = self.linear(silu(self.linear(context, "other.0")), "other.2")[32:]
        previous = self.last_cell[side, card]
        if previous and "placement.cell.weight" in self.w:
            gate = self.linear(context, "placement.context")
            memory = self.w["placement.cell.weight"][previous] / (1 + np.exp(-np.clip(gate, -60, 60)))
            grid += self.w["placement.grid.weight"] @ memory
            grid[previous - 1] += self.linear(context, "placement.repeat")[0]
        return grid

    def choose(self, adapter, decision):
        if decision["micro_action_count"] != 1 or decision["target_cell"][0] < 0 or self.count >= 288:
            return decision
        candidates = adapter.batch.candidates
        if int(candidates.variant[0, decision["candidate_index"][0]]) != 0:
            return decision
        logits = self.card_scores(2)
        choices = []
        for j in range(candidates.mask.shape[1]):
            if not bool(candidates.mask[0, j]) or int(candidates.variant[0, j]) != 0:
                continue
            if float(candidates.cost[0, j]) > float(candidates.elixir[0]) + 1e-6:
                continue
            if not bool(candidates.placement[0, j].any()):
                continue
            raw = adapter.tensorizer.catalog.raw_card_id(int(candidates.visible_card_vocab_id[0, j]))
            if raw in self.cards:
                c = self.cards[raw]
                choices.append((float(logits[c]), j, c))
        if not choices:
            return decision
        _, j, c = max(choices)
        grid = self.placement_scores(2, c).reshape(32, 18)
        view = adapter.tensorizer.perspective
        if view.flip_y:
            grid = grid[::-1]
        if view.flip_x:
            grid = grid[:, ::-1]
        legal = np.asarray(candidates.placement[0, j], dtype=bool)
        cell = int(np.where(legal, grid, -np.inf).argmax())
        self.used += 1
        return dict(
            decision,
            candidate_index=[j, *decision["candidate_index"][1:]],
            candidate_uid=[int(candidates.uid[0, j]), *decision["candidate_uid"][1:]],
            target_cell=[cell, *decision["target_cell"][1:]],
        )


class Hog26Policy(ReplayPolicy):
    """与 FL16 训练场的 1 方视角一致。只将合法性过滤与动作解码交给端上适配器。"""

    model_id = "hog26_tactics"
    deck = (26000021, 26000038, 26000030, 26000010, 26000014, 27000000, 28000000, 28000011)
    towers = ((1, 9000, 29000), (1, 3500, 25500), (1, 14500, 25500),
              (0, 9000, 3000), (0, 3500, 6500), (0, 14500, 6500))

    def __init__(self, source):
        if "tactics.spatial.weight" not in source or "tactics.history.weight" in source:
            raise ValueError("速猪只接受纯神经网络权重；旧人工校准策略仅用于历史复核")
        super().__init__(source)
        self.bound = {}
        self.forces = deque(maxlen=13)
        self.rng = np.random.default_rng()
        self.last_frame = None
        self.champion = "tactics.pace.0.weight" in self.w
        if self.champion != ("tactics.board_norm.weight" in self.w):
            raise ValueError("终极冠军时机与局势权重不完整")
        if self.w["tactics.action.weight"].shape != (126, 64) or self.w["gate.weight"].shape != (1, 193):
            raise ValueError("缺少完整局势策略")

    def observe_board(self, raw):
        tick = raw["tick"]
        if (not raw["ok"] or raw["truncated"] or raw["count"] != len(raw["objects"])
                or raw.get("tickStable") is False or self.last_frame is not None and tick != self.last_frame + 5):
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
        self.observe_rotation(raw["players"], tick)
        if not 130 <= tick < 6000:
            return None
        self.forces.append(forces)
        hand = [0] * 4
        for row in own["hand"]:
            hand[row["handIndex"]] = self.cards[row["cardId"]]
        maximum = [self.bound[i][1] for i in range(6)]
        return np.asarray([tick, tick-self.tick, *hand, *hp, *maximum, *forces, *self.forces[0]], np.int32)

    def scores(self, board, elixir_raw, cards):
        # 训练中圣水按满槽归一化，塔血同时提供绝对和相对尺度。
        b = board.astype(np.float32)
        hand = self.w["tactics.hand.weight"][board[2:6]].sum(0)
        clock = np.asarray([b[0]/6000, np.log1p(b[1])/5], np.float32)
        sequence = "tactics.events.weight" in self.w
        if sequence:
            events = np.asarray(self.public_events)
            history = self.w["tactics.events.weight"][events[:, 0]].ravel()
            elapsed = np.maximum(b[0] / 20 - events[:, 1], 0).astype(np.float32)
            source = np.concatenate((history, np.log1p(elapsed), clock))
        else:
            source = np.concatenate((self.h, clock))
        scout = silu(self.norm(self.linear(source, "tactics.scout.0"), "tactics.scout.1"))
        if sequence:
            scout = silu(self.norm(self.linear(scout, "tactics.scout.3"), "tactics.scout.4"))
        pred = self.linear(scout, "tactics.predict").reshape(7, 124)
        prob = np.exp(pred - pred.max(axis=1, keepdims=True))
        belief = self.linear((prob / prob.sum(1, keepdims=True)).ravel(), "tactics.belief")
        features = np.concatenate((clock, [elixir_raw/100000], hand, b[6:12]/4000,
                                   b[6:12]/np.maximum(b[12:18], 1), np.log1p(b[18::2]),
                                   np.log1p(b[19::2]/1000), scout, belief)).astype(np.float32)
        hidden = silu(self.norm(self.linear(features, "tactics.encode.0"), "tactics.encode.1"))
        z = silu(self.linear(hidden, "tactics.encode.3"))
        if "tactics.towers.life.0.weight" in self.w:
            hp = b[6:12]
            lives = np.stack((hp / np.maximum(b[12:18], 1), np.log1p(hp), 1 / (1 + hp)), 1)
            towers = np.concatenate([
                self.linear(silu(self.linear(life, "tactics.towers.life.0")), "tactics.towers.life.2")
                for life in lives
            ])
            mask = np.zeros(124, np.float32)
            mask[cards] = 1
            fused = silu(self.linear(np.concatenate((towers, mask)), "tactics.towers.fuse.0"))
            z += silu(self.linear(fused, "tactics.towers.fuse.2"))
        if self.champion:
            z = self.norm(z, "tactics.board_norm")
        output = self.linear(z, "tactics.action")
        gate = self.linear(np.append(self.h, np.float32(elixir_raw/100000)), "gate")[0]
        logits = output[2:][cards]
        if self.champion:
            pace = silu(self.linear(np.concatenate((self.h, clock)), "tactics.pace.0"))
            gate += self.linear(pace, "tactics.pace.2")[0]
            logits += self.card_scores(2)[cards]
        return gate + output[0], logits, z

    def grid(self, z, card):
        x = np.concatenate((z, self.w["tactics.card.weight"][card]))
        delta = self.linear(silu(self.linear(x, "tactics.place.0")), "tactics.place.2")
        grid = self.w["tactics.spatial.weight"][card] + delta
        if self.champion:
            grid += self.placement_scores(2, card)
        return grid.reshape(32, 18)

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
            card = self.cards[raw]
            if card in board[2:6]:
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
