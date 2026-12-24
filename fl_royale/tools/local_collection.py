"""按底包生成同一份原生收藏和端上建局卡表。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def collection(v16):
    from native_runner.card_specs import build_card_catalog
    from native_runner.competitive_data import load_competitive_data

    # 等级字段是稀有度内从零开始的索引。16.635.1 的五档上限为 16/14/11/8/6。
    level = 16 if v16 else 11
    minimum = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}
    specs = build_card_catalog().by_id
    cards = {}
    for row in load_competitive_data("card_support")["supported_cards"]:
        cid = int(row["card_id"])
        spec = specs[cid]
        cards[cid] = dict(name=row["name"], forms=int(row["form_availability"]),
                          level=level-minimum[spec.categorical_features["rarity"]],
                          cost=int(spec.elixir_cost), champion=spec.categorical_features["rarity"] == "Champion")
    if v16:
        # 底包 csv_logic/characters/minion_giant_spell.toml、hero_form 和 spells_evolved.csv。
        cards[26000107] = dict(name="MinionGiant", forms=0, level=level-minimum["Rare"], cost=4)
        cards[26000023]["forms"] |= 2
        cards[26000042]["forms"] |= 2
        cards[26000085]["forms"] |= 1
    towers = {159000000: level-1, 159000001: level-6, 159000002: level-9, 159000004: level-9}
    return level, dict(sorted(cards.items())), towers
