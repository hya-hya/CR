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

from functools import lru_cache
from typing import Mapping

from .native_types import NATIVE_OBJECT_ID_ENTITY_KEY_TAG
from .rich_telemetry_adapter import (
    RichCombatEventEnvelope,
    RichDaggerDuchessRuntimeTelemetry,
    RichObjectTelemetry,
    RichPlayerRuntimeTelemetry,
    RichRoyalChefRuntimeTelemetry,
    RichTelemetrySnapshot,
    RichTowerTroopRuntimeEnvelope,
)

# ---- 实机 LogicData gid → 编译 catalog gid 翻译 --------------------------
# LogicData globalId 随构建版本漂移（intl 16.635 新增/改名单位发 hash 型
# gid，编译 catalog 只有旧名/旧 gid）。训练与部署都经本模块合成 rich
# 快照，在此归一化可保证两侧 archetype 口径一致。
_LIVE_GID_MAP: dict | None = None
# 改名单位别名表（实测定案逐条补）：live 名 → 编译 catalog 名。
_LIVE_NAME_RENAMES = {
    "BarrelGoblin": "DartBarrell",
}


def _live_gid_map() -> dict:
    global _LIVE_GID_MAP
    if _LIVE_GID_MAP is not None:
        return _LIVE_GID_MAP
    m: dict = {}
    try:
        import gzip
        import json

        from .paths import PACKAGE_ROOT
        intl = PACKAGE_ROOT / "data" / "competitive_intl"
        comp = PACKAGE_ROOT / "data" / "competitive"
        cat = json.load(
            gzip.open(comp / "model_catalogs.json.gz")
        )["catalogs"]["entity_archetype_catalog"]
        name2cgid = {
            str(form): int(gid)
            for gid, form in cat["character_global_ids"]
        }
        for row in json.load(open(intl / "char_table_live.json")):
            name, lg = row.get("name"), int(row.get("gid") or 0)
            cg = name2cgid.get(name) or name2cgid.get(
                _LIVE_NAME_RENAMES.get(name, ""))
            if cg and lg and lg != cg:
                m[lg] = cg
        projs = json.load(
            gzip.open(comp / "projectiles.json.gz"))["projectiles"]
        pname2cgid = {
            str(p["projectile_name"]): int(p["projectile_global_id"])
            for p in projs
        }
        for name, lg in json.load(
                open(intl / "proj_table_live.json")).items():
            cg = pname2cgid.get(name) or pname2cgid.get(
                _LIVE_NAME_RENAMES.get(name, ""))
            if cg and int(lg) != cg:
                m[int(lg)] = cg
    except Exception:
        pass
    _LIVE_GID_MAP = m
    return m


_CATALOG_GID_SET: set | None = None
_CARD_GID_MAP: dict | None = None


def _catalog_gid_set() -> set:
    """catalog 可解析 gid 全集（character_global_ids 的 gid 列 +
    archetype_keys 中 area:/projectile: 命名空间的数字后缀）。"""
    global _CATALOG_GID_SET
    if _CATALOG_GID_SET is not None:
        return _CATALOG_GID_SET
    s: set = set()
    try:
        import gzip
        import json

        from .paths import PACKAGE_ROOT
        comp = PACKAGE_ROOT / "data" / "competitive"
        cat = json.load(
            gzip.open(comp / "model_catalogs.json.gz")
        )["catalogs"]["entity_archetype_catalog"]
        s.update(int(g) for g, _ in cat["character_global_ids"])
        for key in cat["archetype_keys"]:
            ns, _, raw = str(key).partition(":")
            if ns in ("area", "projectile") and raw.isdigit():
                s.add(int(raw))
    except Exception:
        pass
    _CATALOG_GID_SET = s
    return s


def _card_gid_map() -> dict:
    """cardId → catalog gid（经卡名 + 改名表）。实读 gid 两表皆无时的
    兜底——召唤子体等单位的 live 表项缺失/漂移可由 cardId 直达 form。"""
    global _CARD_GID_MAP
    if _CARD_GID_MAP is not None:
        return _CARD_GID_MAP
    m: dict = {}
    try:
        import gzip
        import json

        from .paths import PACKAGE_ROOT
        intl = PACKAGE_ROOT / "data" / "competitive_intl"
        comp = PACKAGE_ROOT / "data" / "competitive"
        cat = json.load(
            gzip.open(comp / "model_catalogs.json.gz")
        )["catalogs"]["entity_archetype_catalog"]
        name2cgid = {
            str(form): int(gid)
            for gid, form in cat["character_global_ids"]
        }
        cards = json.load(open(intl / "cards_global_intl.json"))
        cards = cards.get("cards", cards) if isinstance(cards, dict) else {}
        name_by_cid = {
            int(cid): str(c["name"])
            for cid, c in cards.items()
            if isinstance(c, dict) and c.get("name")
        }
        for cid, name in name_by_cid.items():
            cg = name2cgid.get(name) or name2cgid.get(
                _LIVE_NAME_RENAMES.get(name, ""))
            if cg:
                m[cid] = cg
        # hero 形态卡（203xxxxx）：基卡名+'Hero' → form gid。
        # 英雄本体实读 gid 漂移时由 cardId 直达 hero archetype，
        # 避免被当词表外实体隐形。
        try:
            from .normal_form_evidence import (
                NORMAL_MODE_HERO_FORM_TO_BASE_CARD)
            for hero_cid, base_cid in (
                    NORMAL_MODE_HERO_FORM_TO_BASE_CARD.items()):
                base_name = name_by_cid.get(int(base_cid))
                if not base_name:
                    continue
                cg = name2cgid.get(base_name + "Hero")
                if cg:
                    m[int(hero_cid)] = cg
        except Exception:
            pass
    except Exception:
        pass
    _CARD_GID_MAP = m
    return m


def _resolve_data_gid(o: Mapping) -> int | None:
    """实体行 → catalog 可解析 gid，不可解析返回 None（实体应不可见）。

    优先级：实读 gid 已在 catalog（实机=编译同空间交集直通）→
    live 名映射 → cardId→卡名→form gid 兜底。词表外实体（新版
    area/效果，如 Earthquake 3703800829）无编译 archetype——
    原数据时代客户端也不会产出它们，不可见是最忠实口径。"""
    dg = o.get("dataGlobalId")
    if not isinstance(dg, int) or isinstance(dg, bool) or dg <= 0:
        return None
    if dg in _catalog_gid_set():
        return dg
    mapped = _live_gid_map().get(dg)
    if mapped:
        return mapped
    cid = o.get("cardId")
    if isinstance(cid, int) and not isinstance(cid, bool):
        cg = _card_gid_map().get(cid)
        if cg:
            return cg
    return None


@lru_cache(maxsize=8192)
def _object(slot, identity, object_index, secondary_index, card, data_id, shield, max_shield, target, validated, troop):
    # 只复用所有字段相等的冻结对象。引用目标已解析为本拍的实体键。
    return RichObjectTelemetry(
        slot=slot,
        native_object_id=identity[2],
        entity_key=identity,
        owner=identity[0],
        object_index=object_index,
        secondary_index=secondary_index,
        card_id=card,
        data_global_id=data_id,
        shield_current=shield,
        shield_maximum=max_shield,
        target_entity_key=target,
        target_entity_validated=validated,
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
        tower_troop_runtime=troop,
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
    rows = raw.get("objects") or ()
    special_tower = False
    for o in rows:
        if o.get("null"):
            continue
        ek_pre = (int(o.get("owner") or 0), NATIVE_OBJECT_ID_ENTITY_KEY_TAG,
                  int(o.get("nativeObjectId") or 0))
        pos_of[(int(o.get("x") or 0), int(o.get("y") or 0))] = ek_pre
        nid2ek[ek_pre[2]] = ek_pre
        gid = o.get("dataGlobalId")
        special_tower |= isinstance(gid, int) and gid in _SPECIAL_TOWER_GIDS
    for o in rows:
        if o.get("null"):
            objects.append(None)
            continue
        owner = int(o.get("owner") or 0)
        nid = int(o.get("nativeObjectId") or 0)
        ek = (owner, NATIVE_OBJECT_ID_ENTITY_KEY_TAG, nid)
        card = int(o.get("cardId") or 0)
        _dg = _resolve_data_gid(o)
        # 实读了 gid 但词表外且带卡（新版 area/效果实体）：编译词表
        # 本无此 archetype，实体按不可见处理——原数据时代亦不可能含它。
        # cardId<=0 的塔/系统实体不滤（词表外是常态，不走 archetype 路）。
        _dg_raw = o.get("dataGlobalId")
        if (_dg is None and card > 0 and isinstance(_dg_raw, int)
                and not isinstance(_dg_raw, bool) and _dg_raw > 0):
            objects.append(None)
            continue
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
        # 特殊塔兵种遥测：battle_env 对配置了 159000002/159000004 的对局
        # 硬要「激活塔携带同型 runtime snapshot」。本版内存布局中真
        # charge 计数器偏移未回收（comp/实体全扫无 0-8 爬坡字段），
        # 取部署口径零值——在线 采集帧 同样永无塔遥测、特征恒 0/0，
        # 零值合成保证训/部特征分布一致，优于编造非零。
        # 旧版可直读 daggers/daggerChargeMs 的构建则回灌真值。
        _ttr = None
        _dg_count = o.get("daggers")
        _gid_raw = o.get("dataGlobalId")
        if isinstance(_dg_count, int) and not isinstance(_dg_count, bool):
            _ttr = RichDaggerDuchessRuntimeTelemetry(
                observed_tick=tick,
                charge_count=max(0, min(8, _dg_count)),
                max_charge_count=8,
                recharge_elapsed_ms=max(0, min(
                    900, int(o.get("daggerChargeMs") or 0))),
                recharge_duration_ms=900,
            )
        elif _gid_raw == 2545895475:          # DaggerDuchess 边塔
            _ttr = RichDaggerDuchessRuntimeTelemetry(
                observed_tick=tick,
                charge_count=0,
                max_charge_count=8,
                recharge_elapsed_ms=0,
                recharge_duration_ms=900,
            )
        elif _gid_raw == 1471932914:          # ChefTowerKing 王塔
            _ttr = RichRoyalChefRuntimeTelemetry(
                observed_tick=tick,
                start_delay_remaining_ms=0,
                start_delay_duration_ms=1,
                cooking_contribution=0,
                contribution_needed=1,
                throw_delay_remaining_ms=None,
                target_native_object_id=None,
            )
        item = _object(
            int(o.get("slot") or len(objects)), ek,
            int(o.get("objectIndex") or 0), int(o.get("secondaryIndex") or 0), card, _dg,
            # 采集帧 直读 comp[2]+0x28/+0x2c（探针同位），无盾时缺省
            int(o["shield"]) if o.get("shield") is not None else None,
            int(o["maxShield"]) if o.get("maxShield") is not None else None,
            tkey, tval, _ttr,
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
        tower_troop_runtime=(RichTowerTroopRuntimeEnvelope(
            generation=gen,
            state_epoch=epoch,
            observation_tick=tick,
            hook_set_attested=False,
            hook_set_installed=False,
            rejected_count=0,
            complete=True,
        ) if (special_tower or any(
            it is not None and it.tower_troop_runtime is not None
            for it in objects))
         else None),
    )


# 特殊塔兵种实机 gid（char_table_live）：在场即需 tower_troop envelope。
_SPECIAL_TOWER_GIDS = frozenset({2545895475, 3191249505, 1471932914})

__all__ = ["synth_rich_snapshot"]
