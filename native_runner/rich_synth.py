"""rich_synth — 普通 采集帧 帧 → RichTelemetrySnapshot 合成。

训练侧链约定 engine observe_atomic 返回 (ordinary, rich) 原子对；外部观测端
（memreader feed / crx headless 训练场）没有引擎侧 rich 事件环，用普通帧
全真字段合成快照顶替——entity_key/owner/card/oid 全真、rich-only 字段置
None、combat/phase/visibility/remaining 运行时为空（capability 记
external_unavailable）。

原实现在 native_runner/natobs_env.NativeObsEnv._synth_snapshot；抽到此中立
模块后在线（natobs）与离线（crx env.observe_atomic）共用同一份合成代码。
"""
from __future__ import annotations

from typing import Mapping

from .native_types import NATIVE_OBJECT_ID_ENTITY_KEY_TAG
from .rich_telemetry_adapter import (
    RichCombatEventEnvelope,
    RichObjectTelemetry,
    RichPlayerRuntimeTelemetry,
    RichTelemetrySnapshot,
)


def synth_rich_snapshot(raw: Mapping, gen: int) -> RichTelemetrySnapshot:
    """采集帧 raw 帧 → RichTelemetrySnapshot（rich-only 字段置 None）。

    gen = 帧生成号（generation/stateEpoch 缺省回填值）。"""
    tick = int(raw.get("tick") or 0)
    gen = int(raw.get("generation") or gen)
    epoch = int(raw.get("stateEpoch") or gen)
    objects: list[RichObjectTelemetry | None] = []
    by_key: dict = {}
    by_nid: dict = {}
    king_key: dict[int, tuple] = {}
    # 坐标精确匹配推断目标：引擎索敌时整值复制目标坐标，航点不复制
    pos_of: dict[tuple[int, int], tuple] = {}
    nid2ek: dict[int, tuple] = {}
    for o in (raw.get("objects") or []):
        if o.get("null"):
            continue
        ek_pre = (int(o.get("owner") or 0), NATIVE_OBJECT_ID_ENTITY_KEY_TAG,
                  int(o.get("nativeObjectId") or 0))
        pos_of[(int(o.get("x") or 0), int(o.get("y") or 0))] = ek_pre
        nid2ek[ek_pre[2]] = ek_pre
    for o in (raw.get("objects") or []):
        if o.get("null"):
            objects.append(None)
            continue
        owner = int(o.get("owner") or 0)
        nid = int(o.get("nativeObjectId") or 0)
        ek = (owner, NATIVE_OBJECT_ID_ENTITY_KEY_TAG, nid)
        card = int(o.get("cardId") or 0)
        # targetOid（采集帧 指针解析命中=validated）；
        # 否则 targetX/Y 精确匹配他实体坐标（推断，不置 validated）
        tkey, tval = None, False
        if o.get("targetOid"):
            tkey = nid2ek.get(int(o["targetOid"]))
            tval = tkey is not None
        if tkey is None:
            cand = pos_of.get((int(o.get("targetX") or -1), int(o.get("targetY") or -1)))
            if cand is not None and cand != ek:
                tkey = cand
        item = RichObjectTelemetry(
            slot=int(o.get("slot") or len(objects)),
            native_object_id=nid,
            entity_key=ek,
            owner=owner,
            object_index=int(o.get("objectIndex") or 0),
            secondary_index=int(o.get("secondaryIndex") or 0),
            card_id=card,
            data_global_id=None,
            # 采集帧 直读 comp[2]+0x28/+0x2c（探针同位），无盾时缺省
            shield_current=(int(o["shield"]) if o.get("shield") is not None else None),
            shield_maximum=(int(o["maxShield"]) if o.get("maxShield") is not None else None),
            target_entity_key=tkey,
            target_entity_validated=tval,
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


__all__ = ["synth_rich_snapshot"]
