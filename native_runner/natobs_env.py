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
import os
import sys
import time
from typing import Any, Mapping

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from native_runner.battle_env import BattleEnvV1, _player
from native_runner.match_factory import MatchConfig, PRINCESS_TOWER_TROOP_ID
from native_runner.rich_telemetry_adapter import (
    RichCombatEventEnvelope,
    RichObjectTelemetry,
    RichPlayerRuntimeTelemetry,
    RichTelemetrySnapshot,
)
from native_runner.cr_native_env import NATIVE_OBJECT_ID_ENTITY_KEY_TAG

_gen_counter = itertools.count(1)

_FIELD_W = 18000
_FIELD_H = 32000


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
        if isinstance(q.get("x"), int):
            q["x"] = _FIELD_W - q["x"]
        if isinstance(q.get("y"), int):
            q["y"] = _FIELD_H - q["y"]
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
        self.env = BattleEnvV1(native=None, ruleset_id=ruleset_id)
        # _rich_snapshot_for 原本向引擎要 observe_atomic；外部观测端用
        # 普通观测合成快照顶替——下游转换代码一个字不改。
        self.env._rich_snapshot_for = self._synth_snapshot  # type: ignore[method-assign]
        self._us = 0
        self._gen = 0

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
        try:
            from dataclasses import replace as _dc_replace
            episode_config = _dc_replace(config, tags=tags)
        except Exception:
            episode_config = config
        env.episode_config = episode_config
        env.episode_id = str(episode_id)
        env._public_metadata_static = None
        env._episode_start_native_tick = 0
        env._invalidate_rich_cache()
        env._ordinary_tower_cache.clear()
        env._action_mask_cache.clear()
        env._action_player_runtime_cache.clear()
        env._events.clear()
        env._event_archive.clear()
        env._pending.clear()
        env._pending_abilities.clear()
        env._revealed = {0: set(), 1: set()}
        env._belief_elixir = {0: (6.0, 6.0), 1: (6.0, 6.0)}
        env._entity_birth.clear()
        env._previous_entities.clear()
        env._previous_rich_objects.clear()
        env._previous_player_runtime.clear()
        env._combat_event_identity = None
        env._combat_next_sequence = None
        env._public_card_play_event_identity = None
        env._public_card_play_next_sequence = None
        env._combat_native_entity_ids.clear()
        env._combat_evolution_entities.clear()
        env._causal_group_by_entity.clear()
        env._combat_event_kind_by_sequence.clear()
        env._phase_event_identity = None
        env._phase_next_sequence = None
        env._phase_events_by_entity.clear()
        env._visibility_event_identity = None
        env._visibility_next_sequence = None
        env._remaining_event_identity = None
        env._remaining_next_sequence = None
        env._remaining_rejected_count_baseline = None
        env._entity_velocity.clear()
        env._previous_towers.clear()
        env._terminated = False
        env._truncated = False
        env._trace.clear()
        env._last_advance_event = False
        env._tower_object_keys = {}
        env._activated_king_tower_ids.clear()
        env._initial_tower_hp.clear()
        env._primed = False
        self._us = int(us_side)

    def observe(self, raw: Mapping[str, Any], *, us_side: int | None = None):
        """采集帧 JSON → ObservationV1（原版 env.observe）。

        训练约定 actor=owner0=下方。真局我方若是 owner1，先整体
        180° 归一化（owner 0↔1 + x'=18000-x + y'=32000-y），
        使 obs 永远站在训练视角。"""
        raw = dict(raw)
        us = self._us if us_side is None else int(us_side)
        if us == 1:
            raw = _flip_raw(raw)
            us = 0
        self._gen = next(_gen_counter)
        raw.setdefault("generation", self._gen)
        raw.setdefault("stateEpoch", self._gen)
        raw.setdefault("ended", bool(raw.get("finalized")))
        # 手牌契约要求 cardId/handIndex/cost 全 int——cost 是卡牌静态
        # 属性，用冻结卡表补齐（探针里来自 CardSelectionBuild，同值）。
        specs = self.env.card_specs
        for p in raw.get("players") or []:
            for lst_key in ("hand", "deck", "cycle"):
                for c in p.get(lst_key) or []:
                    if "cost" not in c and c.get("cardId"):
                        spec = specs.get(int(c["cardId"]))
                        cost = getattr(spec, "elixir_cost", None) if spec is not None else None
                        if cost is not None:
                            c["cost"] = int(cost)
            nc = p.get("nextCard")
            if isinstance(nc, dict) and "cost" not in nc and nc.get("cardId"):
                spec = specs.get(int(nc["cardId"]))
                cost = getattr(spec, "elixir_cost", None) if spec is not None else None
                if cost is not None:
                    nc["cost"] = int(cost)
        self.env._raw = raw
        if not self.env._primed:
            # reset() 首帧绑定块整体镜像：6 塔不齐（加载/残影）时返回
            # None 等下一帧，不产半成品 ObservationV1。
            try:
                self.env._tower_object_keys = self.env._bind_tower_object_keys(raw)
            except Exception:
                return None
            env = self.env
            env._decision_deadline_native = {o: int(raw["tick"]) for o in env.possible_agents}
            env._belief_elixir = {
                owner: (
                    float(_player(raw, owner).get("elixirRaw", 0)) / 10_000.0,
                    float(_player(raw, owner).get("elixirRaw", 0)) / 10_000.0,
                )
                for owner in env.possible_agents
            }
            initial_towers = env._extract_towers(raw)
            env._initial_tower_hp = {t.entity_id: t.max_hitpoints for t in initial_towers}
            env._previous_towers = {t.entity_id: t for t in initial_towers}
            ctx = env._rich_context(raw)
            env._previous_entities = env._raw_entity_map(raw, rich_context=ctx)
            env._prime_combat_event_cursor(ctx.snapshot)
            env._prime_phase_event_cursor(ctx.snapshot)
            env._prime_visibility_event_cursor(ctx.snapshot)
            env._prime_remaining_event_cursor(ctx.snapshot)
            env._previous_rich_objects = {
                cid: ctx.snapshot.objects_by_key[k]
                for k, cid in ctx.canonical_ids.items()
                if k in ctx.visible_keys
            }
            env._previous_player_runtime = dict(ctx.snapshot.players)
            plays = env._consume_native_public_card_plays(ctx)
            env._append_native_public_card_plays(
                plays,
                resolved_pending=(),
                update_belief=False,
                form_aliases=env._native_form_aliases(ctx),
            )
            for eid in env._previous_entities:
                env._entity_birth[eid] = int(raw["tick"])
            env._last_potential = {o: env._potential(o, initial_towers) for o in env.possible_agents}
            env._last_rewards = {0: 0.0, 1: 0.0}
            env._primed = True
        return self.env.observe(owner=us)

    # ------------------------------------------------ synthetic snapshot
    def _synth_snapshot(self, raw: Mapping[str, Any]) -> RichTelemetrySnapshot:
        tick = int(raw.get("tick") or 0)
        gen = int(raw.get("generation") or self._gen)
        epoch = int(raw.get("stateEpoch") or gen)
        objects: list[RichObjectTelemetry | None] = []
        by_key: dict = {}
        by_nid: dict = {}
        king_key: dict[int, tuple] = {}
        for o in (raw.get("objects") or []):
            if o.get("null"):
                objects.append(None)
                continue
            owner = int(o.get("owner") or 0)
            nid = int(o.get("nativeObjectId") or 0)
            ek = (owner, NATIVE_OBJECT_ID_ENTITY_KEY_TAG, nid)
            card = int(o.get("cardId") or 0)
            item = RichObjectTelemetry(
                slot=int(o.get("slot") or len(objects)),
                native_object_id=nid,
                entity_key=ek,
                owner=owner,
                object_index=int(o.get("objectIndex") or 0),
                secondary_index=int(o.get("secondaryIndex") or 0),
                card_id=card,
                data_global_id=None,
                shield_current=None,
                shield_maximum=None,
                target_entity_key=None,
                target_entity_validated=False,
                attack_sequence_stage=None,
                active_effects=None,
                invisible_count=None,
                visibility_state=None,
                projectile=None,
                entity_resource_runtime=None,
                periodic_attack_modifier_runtime=None,
                capture_runtime=None,
                threshold_relocation_runtime=None,
                phase_runtime=None,
                tower_troop_runtime=None,
            )
            objects.append(item)
            by_key[ek] = item
            by_nid[nid] = item
            # player root = 王塔实体（world+0xe0/e8 锚定，owner 一致）
            if card == -1 and int(o.get("x") or 0) == 9000 \
                    and int(o.get("y") or 0) in (3000, 29000):
                king_key[owner] = ek
        players = {
            owner: RichPlayerRuntimeTelemetry(
                owner=owner,
                owner_root_validated=owner in king_key,
                owner_entity_key=king_key.get(owner),
                ability_runtime=(),
                evolution_runtime=(),
            )
            for owner in (0, 1)
        }
        combat_events = RichCombatEventEnvelope(
            generation=gen,
            state_epoch=epoch,
            observation_tick=tick,
            capacity=0,
            hook_set_attested=False,
            hook_set_installed=False,
            capability_status="external_unavailable",
            epoch_first_sequence=0,
            oldest_retained_sequence=0,
            next_sequence=0,
            overflow_count=0,
            sequence_gap_before_oldest=False,
            rejected_capture_count=0,
            complete=True,
            events=(),
        )
        return RichTelemetrySnapshot(
            tick=tick,
            generation=gen,
            state_epoch=epoch,
            objects=tuple(objects),
            objects_by_key=by_key,
            objects_by_native_object_id=by_nid,
            players=players,
            combat_events=combat_events,
            phase_runtime=None,
            visibility_runtime=None,
            remaining_runtime=None,
            tower_troop_runtime=None,
        )


__all__ = ["NativeObsEnv"]
