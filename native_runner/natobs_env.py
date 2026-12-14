"""natobs_env — 外部原生观测 → 训练侧 battle_env 原版 ObservationV1。

训练侧链：engine observe_atomic → RichTelemetrySnapshot →
BattleEnvV1.observe(owner) → ObservationV1 → tensorizer。

本模块复刻同一条链，唯一替换的是观测源：原生采集器 的普通
observe JSON（tick/players/objects 全真值）→ 合成
RichTelemetrySnapshot（entity_key/owner/card/oid 全真、rich-only
字段置 None）→ 未改动的 env.observe() 跑完整 FAIR 转换
（canonical_ids/_extract_towers/_entities/_players/action_mask/
_belief/terminal）→ 与训练完全同构的 ObservationV1。

进程内 hook 独有的 combat events / 运行时包络为空——这是纯外部
方案的硬边界；其余字段语义与引擎一致。
"""
from __future__ import annotations

import itertools
from dataclasses import replace
import os
import sys
import time
from typing import Any, Mapping

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from native_runner.battle_env import BattleEnvError, BattleEnvV1, MIRROR_CARD_ID, _player
from native_runner.match_factory import MatchConfig, PRINCESS_TOWER_TROOP_ID
from native_runner.rich_telemetry_adapter import RichTelemetrySnapshot
from native_runner.rich_synth import synth_rich_snapshot

_gen_counter = itertools.count(1)

_FIELD_W = 18000
_FIELD_H = 32000


class _ExternalBattleEnv(BattleEnvV1):
    def _selection_available(
        self, owner: int, player: Mapping[str, Any], card: Mapping[str, Any],
    ) -> bool:
        if super()._selection_available(owner, player, card):
            return True
        # 采集帧 保留真实手牌位置和卡组槽。固定费的未装备形态卡
        # 可直接用身份和槽位建候选，保留未知的原生命令参数。
        slot = card.get("deckSlot")
        card_id = card.get("cardId")
        deck = player.get("deck") or ()
        if (type(slot) is not int or not 0 <= slot < len(deck)
                or type(card_id) is not int or card_id == MIRROR_CARD_ID
                or type(card.get("cost")) is not int or deck[slot].get("cardId") != card_id):
            return False
        form = card.get("formCode")
        return (type(form) is int and form in (0, 1, 2)) or self._episode_form_mask(owner, card_id) == 0


def _flip_owner(o: Any) -> Any:
    return 1 - int(o) if isinstance(o, int) and not isinstance(o, bool) and o in (0, 1) else o


def _flip_raw(raw: Mapping[str, Any]) -> dict:
    """真局我方=owner1 时的训练视角归一化：owner 0↔1、坐标 180° 旋转、
    crowns/winner 同步换位。塔位经此变换恰好落回 TOWER_LAYOUT 镜像点
    （(9000,3000)↔(9000,29000)、(3500,6500)↔(14500,25500)）。"""
    out = dict(raw)
    players = []
    for p in raw.get("players") or []:
        q = dict(p)
        q["owner"] = _flip_owner(q.get("owner"))
        players.append(q)
    out["players"] = players
    objects = []
    for o in raw.get("objects") or []:
        q = dict(o)
        q["owner"] = _flip_owner(q.get("owner"))
        for key, limit in (("x", _FIELD_W), ("y", _FIELD_H), ("targetX", _FIELD_W), ("targetY", _FIELD_H)):
            coord = q.get(key)
            if type(coord) is int and 0 <= coord <= limit:
                q[key] = limit - coord
        objects.append(q)
    out["objects"] = objects
    crowns = raw.get("crownsRaw")
    if isinstance(crowns, (list, tuple)) and len(crowns) == 2:
        out["crownsRaw"] = [crowns[1], crowns[0]]
    if isinstance(out.get("winner"), int):
        out["winner"] = _flip_owner(out["winner"])
    if isinstance(out.get("resultOwner"), int):
        out["resultOwner"] = _flip_owner(out["resultOwner"])
    return out


class NativeObsEnv:
    """一场战斗的原生 ObservationV1 驱动器。用法::

        env = NativeObsEnv(ruleset_id=RID)
        env.begin(episode_config, us_side)
        obs = env.observe(采集帧_json)      # -> ObservationV1
    """

    def __init__(self, *, ruleset_id: str) -> None:
        # native=None → NativeClashEnv() 仅作占位，不连接任何引擎；
        # 观测数据全部由外部注入。ruleset_id 注入可跳过 manifest 哈希。
        self.env = _ExternalBattleEnv(native=None, ruleset_id=ruleset_id)
        # _rich_snapshot_for 原本向引擎要 observe_atomic；外部观测端用
        # 普通观测合成快照顶替——下游转换代码一个字不改。
        self.env._rich_snapshot_for = self._synth_snapshot  # type: ignore[method-assign]
        self._us = 0
        self._gen = 0
        from collections import deque
        self._hand_hist = deque(maxlen=10)
        self._last_tick = -1
        self._seen_enemy_plays: set[int] = set()
        self._prev_enemy_nids: set[int] = set()
        self._seen_enemy_spell_ticks: dict[int, set[int]] = {}
        self._prev_raw: Mapping[str, Any] | None = None

    def begin(self, episode_config: Any, us_side: int, *, episode_id: str) -> None:
        """开局复位——镜像 reset() 的全部观测态初始化（除引擎 I/O）。"""
        env = self.env
        config = episode_config
        match = MatchConfig(
            deck0=config.deck0,
            deck1=config.deck1,
            seed=int(config.seed or 1),
            game_mode=config.game_mode,
            arena=config.arena,
            location=int(config.tags.get("location", 15000199)),
            level_cap=int(config.tags.get("level_cap", 0)),
            minimum_card_level=int(config.tags.get("minimum_card_level", 0)),
            deck0_form_availability=tuple(
                int(value) for value in config.tags.get("deck0_form_availability", (0,) * 8)
            ),
            deck1_form_availability=tuple(
                int(value) for value in config.tags.get("deck1_form_availability", (0,) * 8)
            ),
            tower_troop0_id=int(config.tags.get("tower_troop0_id", PRINCESS_TOWER_TROOP_ID)),
            tower_troop1_id=int(config.tags.get("tower_troop1_id", PRINCESS_TOWER_TROOP_ID)),
            king_tower_level=(
                int(config.tags["king_tower_level"]) if config.tags.get("king_tower_level") is not None else None
            ),
            end_tick=int(config.tags.get("end_tick", 7200)),
        )
        env.match_config = match
        # reset() 会把解析后的 tower_troop 回填进 episode tags；外部观测端同做，
        # 否则 _configured_tower_troop_id 对缺 tag 的 episode 直接 fail。
        tags = {**dict(config.tags),
                "tower_troop0_id": match.tower_troop0_id,
                "tower_troop1_id": match.tower_troop1_id}
        env.episode_config = replace(config, tags=tags)
        env.episode_id = str(episode_id)
        env._public_metadata_static = None
        env._episode_start_native_tick = 0
        env._reset_observation_state()
        env._primed = False
        self._us = int(us_side)
        self._hand_hist.clear()  # (tick, owner0_hand_tuple) 最近几帧，供出牌注入反查
        self._seen_enemy_plays.clear()
        self._prev_enemy_nids.clear()
        self._seen_enemy_spell_ticks.clear()
        self._prev_raw = None
        self._last_tick = -1

    def observe(self, raw: Mapping[str, Any], *, us_side: int | None = None):
        """接收一个 采集帧 帧并返回 actor0 视角的 FAIR 观测。"""
        if not self.ingest(raw, us_side=us_side):
            return None
        return self.observe_current()

    def observe_current(self):
        return self.env.observe(owner=0)

    @property
    def terminated(self) -> bool:
        return self.env._terminated

    def ingest(self, raw: Mapping[str, Any], *, us_side: int | None = None) -> bool:
        """更新观测与事件历史，模型可在独立的决策频率上读取。"""
        tick = raw.get("tick")
        if type(tick) is not int or tick < 0:
            raise ValueError("采集帧 缺少非负整数 tick")
        if tick <= self._last_tick:
            return False
        us = self._us if us_side is None else int(us_side)
        raw = _flip_raw(raw) if us == 1 else dict(raw)
        # 词表外实体（新版 area/效果 LogicData，如 Earthquake
        # 3703800829）编译词表本无 archetype——在 raw 层剔除使其
        # 对 _raw_entity_map 与 rich 合成同时不可见；rich_synth
        # 的 None 占位只兜其它直调方。
        objs = raw.get("objects")
        if objs:
            from native_runner.rich_synth import _resolve_data_gid
            for slot, o in enumerate(objs):
                if o.get("null"):
                    continue
                # 塔/系统实体 cardId<=0 不可滤（词表外是常态，且不
                # 走 entity archetype 路）——只滤 cardId>0 的作战实体。
                _dg_raw = o.get("dataGlobalId")
                if (int(o.get("cardId") or 0) > 0
                        and isinstance(_dg_raw, int)
                        and not isinstance(_dg_raw, bool)
                        and _dg_raw > 0
                        and _resolve_data_gid(o) is None):
                    # 原位 null 化：删行会让后续 slot 与下标错位
                    # （RichTelemetryMerge 要求 slot==enumerate 下标）。
                    if objs is raw.get("objects"):
                        raw["objects"] = list(objs)
                    raw["objects"][slot] = {**o, "null": True}
        self._gen = next(_gen_counter)
        raw.setdefault("generation", self._gen)
        raw.setdefault("stateEpoch", self._gen)
        raw.setdefault("ended", bool(raw.get("finalized")))
        # 手牌契约要求 cardId/handIndex/cost 全 int——cost 是卡牌静态
        # 属性，用冻结卡表补齐（探针里来自 CardSelectionBuild，同值）。
        specs = self.env.card_specs
        players = []
        for p in raw.get("players") or []:
            p = dict(p)
            for lst_key in ("hand", "deck", "cycle"):
                rows = p.get(lst_key) or []
                enriched = []
                for c in rows:
                    if "cost" not in c and c.get("cardId"):
                        spec = specs.get(int(c["cardId"]))
                        cost = getattr(spec, "elixir_cost", None) if spec is not None else None
                        if cost is not None:
                            c = {**c, "cost": int(cost)}
                    enriched.append(c)
                if rows:
                    p[lst_key] = enriched
            nc = p.get("nextCard")
            if isinstance(nc, dict) and "cost" not in nc and nc.get("cardId"):
                spec = specs.get(int(nc["cardId"]))
                cost = getattr(spec, "elixir_cost", None) if spec is not None else None
                if cost is not None:
                    p["nextCard"] = {**nc, "cost": int(cost)}
            players.append(p)
        raw["players"] = players
        env = self.env
        prev_raw = self._prev_raw
        if prev_raw is not None:
            env._ingest_observation_transition(prev_raw, raw)
        else:
            try:
                keys = env._bind_tower_object_keys(raw)
            except BattleEnvError:
                return False
            env._prime_observation_state(raw, keys)
            env._primed = True
            # 首帧既有敌方实体当初始状态种子，不算出牌
            for o in raw.get("objects") or []:
                if not o.get("null") and int(o.get("owner") or 0) == 1:
                    nid = int(o.get("nativeObjectId") or 0)
                    if nid:
                        self._seen_enemy_plays.add(nid)
        # 敌方出牌事件合成：新敌方实体（owner=1、cardId>0）→ action_executed，
        # 对齐训练侧公开出牌事件流（revealed+事件窗）。
        fresh_nids: set[int] = set()
        for o in raw.get("objects") or []:
            if o.get("null") or int(o.get("owner") or 0) != 1:
                continue
            cid = int(o.get("cardId") or 0)
            nid = int(o.get("nativeObjectId") or 0)
            if nid:
                fresh_nids.add(nid)
            if cid <= 0 or not nid or nid in self._seen_enemy_plays:
                continue
            self._seen_enemy_plays.add(nid)
            # 冠军形态实体的 cardId 报形态卡（Berserker_hero=203000076 等），
            # 进化形态报运行时形态卡（130xxxxx）。公开出牌契约以 base 卡
            # 记账——三级解析：卡组直命中 → hero 别名 → 槽位实读（槽位
            # cardData 进化后报形态 id，槽位下标回查 episode 卡组 base）。
            from native_runner.normal_form_evidence import (
                NORMAL_MODE_HERO_FORM_TO_BASE_CARD)
            deck1 = (self.env.episode_config.deck1
                     if self.env.episode_config is not None else ())
            base_cid = cid if cid in deck1 else int(
                NORMAL_MODE_HERO_FORM_TO_BASE_CARD.get(cid, cid))
            if base_cid not in deck1:
                for _i, _dc in enumerate(
                        _player(raw, 1).get("deck") or ()):
                    if (int(_dc.get("cardId") or 0) == cid
                            and _i < len(deck1)):
                        base_cid = int(deck1[_i])
                        break
            if base_cid not in deck1:
                continue
            self.env._revealed[1].add(base_cid)
            self.env._emit_event(
                tick=self.env._canonical_tick(int(raw["tick"])),
                event_type="action_executed",
                owner=1,
                card_id=base_cid,
                position=(float(o.get("x") or 0), float(o.get("y") or 0)),
                data={
                    "source": "entity_spawn_external",
                    "visible_card_id": base_cid,
                    "effective_card_id": base_cid,
                    "native_effective_card_id": cid,
                    "native_object_id": nid,
                },
            )
        # 敌方法术推断：elixir 大额掉落 + 窗口内无新实体 = 无实体牌。
        # 候选=敌方卡组里 cost≈drop 且 kind=spell 的卡；唯一命中才发
        # 事件（歧义宁可漏报不错报——错卡污染 belief 比缺事件更伤）。
        if prev_raw is not None and env._primed:
            pe = _player(prev_raw, 1).get("elixirRaw")
            ce = _player(raw, 1).get("elixirRaw")
            new_ent = bool(fresh_nids - self._prev_enemy_nids)
            if isinstance(pe, int) and isinstance(ce, int):
                drop = (pe - ce) / 10_000.0
                if 1.0 <= drop <= 10.0 and not new_ent:
                    # 优先内存直读的真敌方卡组；没有才退回 episode 卡组
                    deck_cards = [
                        int(c.get("cardId") or 0)
                        for c in (_player(raw, 1).get("deck") or ())
                        if int(c.get("cardId") or 0) > 0]
                    if not deck_cards and env.match_config is not None:
                        deck_cards = list(env.match_config.deck1)
                    cands = [
                        c for c in deck_cards
                        if self.env.card_specs.get(c) is not None
                        and getattr(self.env.card_specs[c].kind, "value", "") == "spell"
                        and self.env.card_specs[c].elixir_cost is not None
                        and abs(float(self.env.card_specs[c].elixir_cost) - drop) < 0.51
                    ]
                    if len(cands) == 1 and cands[0] not in self._seen_enemy_spell_ticks.get(
                            int(raw["tick"]) // 22, set()):
                        cid = int(cands[0])
                        self._seen_enemy_spell_ticks.setdefault(
                            int(raw["tick"]) // 22, set()).add(cid)
                        self.env._revealed[1].add(cid)
                        self.env._emit_event(
                            tick=self.env._canonical_tick(int(raw["tick"])),
                            event_type="action_executed",
                            owner=1,
                            card_id=cid,
                            data={
                                "source": "elixir_drop_inferred",
                                "visible_card_id": cid,
                                "effective_card_id": cid,
                                "native_effective_card_id": cid,
                                "elixir_drop": drop,
                            },
                        )
        self._prev_enemy_nids = fresh_nids
        self._prev_raw = raw
        self._last_tick = tick
        self._hand_hist.append((tick, tuple(_player(raw, 0).get("hand") or ())))
        return True

    # ------------------------------------------------ synthetic snapshot
    def _synth_snapshot(self, raw: Mapping[str, Any]) -> RichTelemetrySnapshot:
        # 合成实现已抽到 native_runner/rich_synth.py（离线 crx 训练场共用）。
        return synth_rich_snapshot(raw, self._gen)


    # ------------------------------------------------ pending injection
    def note_own_play(self, card_id: int, *, x: int | None = None,
                      y: int | None = None, now_ms: int | None = None) -> bool:
        """bot 确认出牌（点按已核验）→ 注入训练同款 _PendingRecord。

        与训练侧一致：queued 态进入 ObservationV1.pending_actions 且其
        cost 占用圣水额度；env 自带的 reconcile（手牌同位同卡消失=
        executed、仍在=rejected）在后续 observe() 自动结案。
        """
        from native_runner.battle_env import _PendingRecord
        from native_runner.contracts import ActionV1, ActionKind, TargetKind
        card_id = int(card_id)
        # 在最近手牌快照里找该卡的 handIndex/deckSlot/cardParameter
        hit = None
        for _tk, hand in reversed(self._hand_hist):
            for c in hand:
                if int(c.get("cardId") or 0) == card_id:
                    hit = c
                    break
            if hit is not None:
                break
        if hit is None:
            return False
        spec = self.env.card_specs.get(card_id)
        cost = int(getattr(spec, "elixir_cost", 0) or 0)
        ms = int(now_ms if now_ms is not None else time.time() * 1000)
        grid_ok = x is not None and y is not None and \
            0 <= int(x) < 18 and 0 <= int(y) < 32
        # building 类 pending 必走 _world_target——无格子坐标注入会断言
        # 崩；宁可不注入也不产坏 obs。
        if not grid_ok and spec is not None and getattr(spec.kind, "value", "") == "building":
            return False
        action = ActionV1(
            owner=0,
            kind=ActionKind.PLAY_CARD,
            hand_slot=int(hit.get("handIndex") or 0),
            card_id=card_id,
            target_kind=TargetKind.GRID if grid_ok else TargetKind.NONE,
            target_grid=(int(x), int(y)) if grid_ok else None,
            requested_at_ms=ms,
            generated_at_ms=ms,
            action_id=f"live-{ms}-{card_id}",
        )
        self.env._pending.append(_PendingRecord(
            action=action,
            card_id=card_id,
            effective_card_id=card_id,
            native_effective_card_id=card_id,
            requested_native_tick=self._last_tick,
            expected_native_tick=self._last_tick + 20,
            hand_slot=int(hit.get("handIndex") or 0),
            # 采集帧 手牌无 cardParameter 字段（reconcile 缺省 -1）——
            # 必须对齐否则同卡比对恒 false、pending 误报 executed。
            card_parameter=int(hit.get("cardParameter", -1)
                               if hit.get("cardParameter") is not None else -1),
            deck_slot=int(hit.get("deckSlot") or 0),
            cost=cost,
            form_code=0,
            native_form_code=0,
            form_name="base",
            requested_at_ms=ms,
            generated_at_ms=ms,
            inference_end_ms=ms,
        ))
        return True


__all__ = ["NativeObsEnv"]
