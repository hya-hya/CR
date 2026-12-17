"""为两个底包生成独立卡表，避免互相覆盖。"""
import sys
sys.dont_write_bytecode = True
from local_collection import ROOT, collection

_, cards, towers = collection(True)
destination = ROOT / "baseline/native_runner/probe/local_card_catalog_v16.inc"
destination.write_text(
    "// 由 tools/generate_local_cards.py 从本地收藏清单生成。\n"
    "struct LocalCardLevel { int id; int level; int forms; };\nconstexpr LocalCardLevel kLocalCards[] = {\n" +
    "".join(f"  {{{cid}, {c['level']}, {c['forms']}}},\n" for cid, c in cards.items()) +
    "};\nconstexpr LocalCardLevel kLocalSupportCards[] = {\n" +
    "".join(f"  {{{cid}, {level}, 0}},\n" for cid, level in towers.items()) +
    "};\nstruct LocalCardCost { int id; int cost; };\nconstexpr LocalCardCost kLocalCardCosts[] = {\n" +
    "".join(f"  {{{cid}, {c['cost']}}},\n" for cid, c in cards.items()) + "};\n", encoding="utf-8")
