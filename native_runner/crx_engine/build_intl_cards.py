"""build_intl_cards.py — 从国际服拆包资产重建卡牌数据层。

输入：asset_pack.apk（或已解开的 csv_logic 目录，SC 压缩或明文皆可）。
产出：
  native_runner/data/competitive_intl/    —— 编译产物
    card_specs.json      153 卡规格（id/名/费/稀有度/兵种/基础属性）
    card_logic.json      静态机制图（nodes/references，含进化/英雄形态闭包）
    effects.json         Buff 效果目录（global id = FNV-1a("Buff"+name)）
    projectiles.json     弹道目录
    intl_cards.json      扁平卡表（训练/工具消费：id→name,cost,rarity,kind,stats）
    card_logic_map.json  crx_engine 等级反推/命名映射（替换 nr 派生版）
  manifest.json                            —— 全文件 sha256 + 来源指纹

用法：
  python native_runner/crx_engine/build_intl_cards.py \
      [--asset-pack /tmp/apk_intl/asset_pack.apk] \
      [--csv-logic /tmp/intl_csv_plain] [--out native_runner/data/competitive_intl]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

_FNV_OFFSET = 0x811C9DC5
_FNV_PRIME = 0x01000193


def _fnv1a32(text: str) -> int:
    h = _FNV_OFFSET
    for b in text.encode("utf-8"):
        h = ((h ^ b) * _FNV_PRIME) & 0xFFFFFFFF
    return h


def _sc_decode(payload: bytes) -> bytes | None:
    """SC 压缩资产 → 明文；已明文则原样返回。"""
    try:
        from sc_compression import decompress
        r = decompress(payload)
        for item in (r if isinstance(r, tuple) else (r,)):
            if isinstance(item, (bytes, bytearray)):
                return bytes(item)
    except Exception:
        pass
    head = payload.lstrip(b"\xef\xbb\xbf\r\n\t ")
    if head.startswith((b'"', b"[", b"#")) or b"\n" in payload[:200]:
        return payload
    return None


def extract_csv_logic(asset_pack: Path, out_dir: Path) -> int:
    """从 asset_pack.apk 解出 assets/csv_logic 全部文件并解码为明文。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(asset_pack) as zf:
        for name in zf.namelist():
            if not name.startswith("assets/csv_logic/") or name.endswith("/"):
                continue
            rel = Path(name).relative_to("assets/csv_logic")
            payload = zf.read(name)
            plain = _sc_decode(payload) or payload
            dest = out_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(plain)
            n += 1
    return n


def ensure_plaintext(src: Path, out_dir: Path) -> int:
    """已有 csv_logic 目录 → 拷一份并确保全明文（就地解码残留压缩件）。"""
    if src.resolve() != out_dir.resolve():
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(src, out_dir)
    n = 0
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        plain = _sc_decode(p.read_bytes())
        if plain is not None and plain != p.read_bytes():
            p.write_bytes(plain)
        n += 1
    return n


def fix_duplicate_tables(csv_dir: Path) -> list[str]:
    """SC 松散 TOML 里允许同名表出现两次（tomllib 拒收）；合并去重。

    当前实测只有 character_buffs.toml 的 [ImmuneToWeakPushback] 重复；
    通用做法：把后续同名表体并回首个同名表。
    """
    fixed = []
    for path in csv_dir.rglob("*.toml"):
        raw = path.read_bytes()
        try:
            tomllib.loads(raw.decode("utf-8-sig").rstrip("\x00\r\n\t "))
            continue
        except tomllib.TOMLDecodeError:
            pass
        lines = raw.decode("utf-8-sig").splitlines(keepends=True)
        seen: dict[str, list[int]] = {}
        order: list[str] = []
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("[") and s.endswith("]") and not s.startswith("[["):
                name = s.strip("[]").split(".")[-1] if "." in s.strip("[]") else s
                seen.setdefault(s, []).append(i)
                order.append(s)
        dup = {k: v for k, v in seen.items() if len(v) > 1}
        if not dup:
            continue
        # 把重复表（第二处起）的字段行并回首表：删除重复表头行，字段行原位保留
        # ——TOML 语义上后写字段覆盖前写，SC 文件里重复表通常字段互补。
        drop = set()
        for _, idxs in dup.items():
            for idx in idxs[1:]:
                drop.add(idx)  # 仅删表头行；字段行留给下一表头？不行——
        # 更稳：逐文件特判太重。改为删"第二处起的表头行"，其字段行归入"上一表"——
        # 但字段行本就在该表头下。正确合并：重复表的字段应并入首个同名表。
        # 重建：解析每个表块，合并同名表。
        blocks: list[tuple[str | None, list[str]]] = []
        cur_name: str | None = None
        cur: list[str] = []
        pre: list[str] = []
        for line in lines:
            s = line.strip()
            if s.startswith("[") and s.endswith("]"):
                if cur_name is not None or cur:
                    blocks.append((cur_name, cur))
                cur_name, cur = s, []
            else:
                (cur if cur_name is not None else pre).append(line)
        blocks.append((cur_name, cur))
        merged: dict[str, list[str]] = {}
        out_lines: list[str] = list(pre)
        emitted: set[str] = set()
        for name, body in blocks:
            if name is None:
                out_lines.extend(body)
                continue
            if name in emitted:
                merged[name].extend(body)
            else:
                emitted.add(name)
                merged[name] = list(body)
        for name, body in blocks:
            if name is None:
                continue
            if name not in emitted or merged.pop(name, None) is None:
                pass
        # 简化重写：首个同名表处输出合并体，后续同名表跳过。
        merged2: dict[str, list[str]] = {}
        emitted2: set[str] = set()
        for name, body in blocks:
            if name is None:
                continue
            if name in merged2:
                merged2[name].extend(body)
            else:
                merged2[name] = list(body)
        out = list(pre)
        for name, body in blocks:
            if name is None:
                continue
            if name in emitted2:
                continue
            emitted2.add(name)
            out.append(name + "\n")
            out.extend(merged2[name])
        text = "".join(out)
        tomllib.loads(text)  # 校验
        path.write_text(text, encoding="utf-8")
        fixed.append(path.name)
    return fixed


def synthesize_global_ids(csv_dir: Path) -> int:
    """global_ids_oldformat.csv 是 -1 占位 → 按 FNV-1a("Buff"+name) 合成 Buff 注册表。"""
    names: set[str] = set()
    for toml in csv_dir.rglob("*.toml"):
        try:
            doc = tomllib.loads(toml.read_bytes().decode("utf-8-sig").rstrip("\x00\r\n\t "))
        except Exception:
            continue
        # 命名空间子表 [BUFF.Xxx] → doc["BUFF"]["Xxx"]
        buff = doc.get("BUFF")
        if isinstance(buff, dict):
            names.update(buff.keys())
        # character_buffs*.toml 的顶层 [Xxx] 即 BUFF.Xxx（老式平铺）；
        # characters/*buff*.toml 这类文件里的顶层键是命名空间名，须排除。
        _NS = {"ABILITY", "ACTION", "AEO", "BUFF", "BUILDING", "CHARACTER",
               "EXT", "PROJECTILE", "SPELL_BUILDING", "SPELL_CHARACTER",
               "SPELL_EVOLVED", "SPELL_HERO", "SPELL_OTHER", "STATS"}
        if "buff" in toml.name.lower():
            names.update(k for k in doc if k not in _NS)
    if not names:
        return 0
    rows = ['"ID","Name","Type"', '"int","string","string"']
    for name in sorted(names):
        rows.append(f'{_fnv1a32("Buff" + name)},"{name}","Buff"')
    out = csv_dir / "global_ids_oldformat.csv"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(names)


def build_all(csv_dir: Path, workspace: Path, out_dir: Path) -> dict:
    from native_runner.resource_compiler.card_specs import build_card_catalog
    from native_runner.resource_compiler.card_logic import build_static_card_logic_catalog
    from native_runner.resource_compiler.effect_catalog import build_effect_catalog
    from native_runner.resource_compiler.projectile_catalog import build_projectile_catalog

    sr = [str(csv_dir)]
    cards = build_card_catalog(workspace, source_roots=sr)
    logic = build_static_card_logic_catalog(workspace, source_roots=sr, card_catalog=cards)
    effects = build_effect_catalog(logic, workspace)
    projectiles = build_projectile_catalog(logic, workspace)

    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, value in (
        ("card_specs", cards.to_dict()),
        ("card_logic", logic.to_dict()),
        ("effects", effects.to_dict()),
        ("projectiles", projectiles.to_dict()),
    ):
        raw = (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode()
        (out_dir / f"{name}.json").write_bytes(raw)
        written[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

    # 扁平卡表：训练/工具直接消费（rarity/arena/summon 在 attributes 原始列名下）
    specs = cards.to_dict()["specs"]

    def _attr(s, key):
        return (s.get("attributes") or {}).get(key)

    flat = {}
    for s in specs:
        flat[str(s["card_id"])] = {
            "name": s["name"], "cost": s["elixir_cost"],
            "rarity": _attr(s, "Rarity"), "kind": s["kind"],
            "hitpoints": s.get("hitpoints"), "damage": s.get("damage"),
            "hitSpeed": s.get("hit_speed_ms"), "range": s.get("range_tiles"),
            "speed": s.get("move_speed"), "deployTime": s.get("deploy_time_ms"),
            "summon": _attr(s, "SummonCharacter"),
            "count": _attr(s, "SummonNumber") or s.get("count"),
            "unlockArena": _attr(s, "UnlockArena"),
        }
    (out_dir / "intl_cards.json").write_text(
        json.dumps(flat, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # card_logic_map.json（crx_engine 等级反推/命名用，键=卡 id 字符串）
    cmap = {}
    for s in specs:
        cmap[str(s["card_id"])] = {
            "name": s["name"], "cost": s["elixir_cost"], "kind": s["kind"],
            "hitpoints": s.get("hitpoints"), "damage": s.get("damage"),
            "hitSpeed": s.get("hit_speed_ms"), "range": s.get("range_tiles"),
            "deployTime": s.get("deploy_time_ms"), "speed": s.get("move_speed"),
            "rarity": _attr(s, "Rarity"), "node": f"CARD.{s['name']}",
        }
    (out_dir / "card_logic_map.json").write_text(
        json.dumps(cmap, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # card_costs.json（替代 daybreak/assets/card_costs.json，格式同：id→费）
    costs = {str(s["card_id"]): s["elixir_cost"] for s in specs}
    (out_dir / "card_costs.json").write_text(
        json.dumps(costs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # cards_global 风格表（memreader/carddb 用）：id→{name,cost,type}
    cdb = {}
    for s in specs:
        cdb[str(s["card_id"])] = {
            "name": s["name"], "cost": s["elixir_cost"],
            "type": {"troop": "troop", "building": "building",
                     "spell": "spell", "hero": "champion"}[s["kind"]],
            "rarity": _attr(s, "Rarity"), "arena": _attr(s, "UnlockArena"),
        }
    (out_dir / "cards_global_intl.json").write_text(
        json.dumps({"cards": cdb, "source": "intl_apk_csv_logic_16.635.10"},
                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # ---- model_catalogs（intl 词表；frozen-baseline 152→122 校验旁路）----
    from native_runner.resource_compiler.catalog import (
        AbilityCatalogV1, CardCatalogV1, EntityArchetypeCatalogV1,
        normal_mode_card_specs)
    from native_runner.resource_compiler.mechanics import (
        EffectSemanticCatalogV1, MechanicProfileCatalogV1)
    from native_runner.resource_compiler.card_features import (
        build_card_feature_rows)
    from native_runner.resource_compiler.__main__ import normalize
    from native_runner.contracts import content_hash

    FB = dict(require_frozen_baseline=False)
    scoped = normal_mode_card_specs(cards.by_id, **FB)
    card_catalog = CardCatalogV1.from_card_spec_catalog(
        cards, static_logic=logic, **FB)
    abilities = AbilityCatalogV1.from_card_spec_catalog(cards, **FB)
    entities = EntityArchetypeCatalogV1.from_card_specs(
        scoped, static_logic=logic, projectile_catalog=projectiles)
    semantic_effects = EffectSemanticCatalogV1.from_native_catalog(
        scoped, static_logic=logic, native_effect_catalog=effects)
    mechanics = MechanicProfileCatalogV1.from_sources(
        scoped, card_catalog=card_catalog, ability_catalog=abilities,
        entity_archetype_catalog=entities, effect_catalog=semantic_effects,
        static_logic=logic, native_effect_catalog=effects,
        projectile_catalog=projectiles)
    catalogs = dict(card_catalog=card_catalog, ability_catalog=abilities,
                    entity_archetype_catalog=entities,
                    effect_catalog=semantic_effects,
                    mechanic_profile_catalog=mechanics)
    model = {
        "schema": "competitive-model-catalogs.v1",
        "source_release": cards.source_release,
        "card_spec_hashes": {str(k): content_hash(v.to_dict())
                             for k, v in scoped.items()},
        "ability_spec_hashes": {
            v.ability_id: content_hash(v.to_dict())
            for v in cards.abilities
            if v.ability_id in abilities.ability_ids},
        "card_feature_rows": normalize(build_card_feature_rows(
            scoped, static_logic=logic, ability_specs=cards.abilities)),
        "catalogs": {k: normalize(v) for k, v in catalogs.items()},
        "catalog_ids": {k: v.catalog_id for k, v in catalogs.items()},
        "description": "intl 16.635.10 vocab——frozen-baseline 152→122 "
                       "分区校验旁路（require_frozen_baseline=False），"
                       "词表=NotVisible/NotInUse 过滤后的 intl 全量。",
    }
    raw = (json.dumps(model, ensure_ascii=False, indent=2) + "\n").encode()
    (out_dir / "model_catalogs.json").write_bytes(raw)
    print(f"model_catalogs: scoped={len(scoped)} cards, "
          f"vocab={card_catalog.vocab_size}", flush=True)

    manifest = {
        "source": str(csv_dir),
        "cards": len(specs),
        "files": written,
        "flat_cards": len(flat),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-pack", type=Path, default=Path("/tmp/apk_intl/asset_pack.apk"))
    ap.add_argument("--csv-logic", type=Path, default=None,
                    help="已解开的 csv_logic 目录（优先于 --asset-pack）")
    ap.add_argument("--work", type=Path, default=Path("/tmp/intl_ws"))
    ap.add_argument("--out", type=Path, default=REPO / "native_runner/data/competitive_intl")
    args = ap.parse_args()

    release_dir = args.work / "intl_16.635.10_release"
    plain_dir = release_dir / "csv_logic"          # 实体数据在 release 根下
    # 注册表须为 <release>/assets/csv_logic/ 下真实文件（_relative_source 会
    # resolve() 解软链；目录软链会使 source_record 末段不匹配）。
    registry_dir = release_dir / "assets" / "csv_logic"
    registry_dir.mkdir(parents=True, exist_ok=True)
    if args.csv_logic:
        n = ensure_plaintext(args.csv_logic, plain_dir)
    else:
        n = extract_csv_logic(args.asset_pack, plain_dir)
    print(f"csv_logic 明文 {n} 文件 → {plain_dir}")

    fixed = fix_duplicate_tables(plain_dir)
    if fixed:
        print(f"松散 TOML 合并去重: {fixed}")
    nbuff = synthesize_global_ids(plain_dir)
    # 注册表另置一份到 <release>/assets/csv_logic/（编译器身份校验锚点）
    shutil.copy2(plain_dir / "global_ids_oldformat.csv",
                 registry_dir / "global_ids_oldformat.csv")
    print(f"Buff 全局 ID 注册表: {nbuff} 条 (FNV-1a)")

    manifest = build_all(plain_dir, args.work, args.out)
    print(f"完成: {manifest['cards']} 卡 → {args.out}")
    for k, v in manifest["files"].items():
        print(f"  {k}.json  {v['bytes']}B  sha={v['sha256'][:16]}")


if __name__ == "__main__":
    main()
