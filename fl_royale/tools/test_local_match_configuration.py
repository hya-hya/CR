"""Local deck/form boundary checks against the pinned native match schema."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"build/mobile-semantics"))
from mobile_fair import create_match, CARDS, LEVEL, TOWERS

class LocalMatchConfigurationTest(unittest.TestCase):
    def test_independent_opponent_and_native_form_choices(self):
        human={"cards":[26000000,26000014,26000018,28000001,28000000,26000003,26000001,26000005],
               "forms":[3,3,2,0,0,3,1,2],"choices":{"MiniPekka":2}}
        # Use the catalog's actual capability masks, including future base-only cards.
        from native_runner.competitive_data import load_competitive_data
        support={int(row["card_id"]):row for row in load_competitive_data("card_support")["supported_cards"]}
        human["forms"]=[int(support[card]["form_availability"]) for card in human["cards"]]
        hero_name=str(support[26000018]["name"])
        human["choices"]={hero_name:2}
        human["active"]=[1,2,2,0,0,0,0,0]
        enemy=[26000021,26000014,26000038,26000030,26000010,27000000,28000000,28000011]
        payload=json.loads(create_match(json.dumps(human),"general",json.dumps(enemy)))
        battle=payload["battle"]
        self.assertEqual([card["d"] for card in battle["deck1"]["sp"]],enemy)
        self.assertEqual(battle["deck0"]["cf"][hero_name],2)
        self.assertEqual([row.get("el",0) for row in battle["deck0"]["sp"]],[1,2,2,0,0,0,0,0])
        self.assertEqual((battle["lvlcap"],battle["cardlvlmin"]),(LEVEL,LEVEL))
        self.assertEqual([row["kt"] for row in battle["hbd"]],[LEVEL,LEVEL])
        self.assertEqual((payload["cmd"],payload["evt"]),([],[]))
        # A later player edit must not alter an explicitly saved opponent deck.
        human["cards"][0]=26000002
        human["forms"][0]=int(support[26000002]["form_availability"])
        human["active"][0]=0
        later=json.loads(create_match(json.dumps(human),"general",json.dumps(enemy)))
        self.assertEqual(later["battle"]["deck1"],battle["deck1"])

    def test_saved_equipment_overrides_each_model_default(self):
        human=[26000000,26000001,26000005,28000001,28000000,26000003,26000014,26000018]
        saved={"cards":[27000000,26000014,26000010,26000021,28000000,26000038,26000030,28000011],
               "forms":[1,2,1,0,0,0,0,0],"active":[1,2,1,0,0,0,0,0],"tower":159000002}
        for model,default in (("firstlight_hog26_legacy","mirror"),("firstlight_hog26_legacy","hog26")):
            with self.subTest(model=model):
                def battle(opponent):
                    return json.loads(create_match(json.dumps(human),model,opponent,default))["battle"]
                configured=battle(json.dumps(saved))
                enemy=configured["deck1"]
                self.assertEqual([row["d"] for row in enemy["sp"]],saved["cards"])
                self.assertEqual([row.get("el",0) for row in enemy["sp"]],saved["active"])
                self.assertEqual(enemy["sc"][0]["d"],saved["tower"])
                restored=battle("")
                self.assertEqual(configured["deck0"],restored["deck0"])
                expected=human if default=="mirror" else saved["cards"]
                self.assertEqual([row["d"] for row in restored["deck1"]["sp"]],expected)
                self.assertEqual(restored["deck1"]["sc"][0]["d"],159000000)

    @unittest.skipUnless(LEVEL == 16, "仅限 16.635.1 底包")
    def test_full_collection_and_max_levels(self):
        self.assertEqual(len(CARDS),123)
        self.assertEqual(sum(bool(c["forms"] & 1) for c in CARDS.values()),43)
        self.assertEqual(sum(bool(c["forms"] & 2) for c in CARDS.values()),26)
        self.assertEqual(TOWERS,{159000000:15,159000001:10,159000002:7,159000004:7})
        for i,cid in enumerate(CARDS):
            ids=[cid]+[other for other in CARDS if other!=cid][:7]
            tower=list(TOWERS)[i%4]
            deck=dict(cards=ids,forms=[CARDS[c]["forms"] for c in ids],tower=tower)
            battle=json.loads(create_match(json.dumps(deck),"firstlight_hog26_legacy"))["battle"]
            for owner in (0,1):
                self.assertEqual(battle["hbd"][owner]["kt"],16)
                self.assertEqual(battle[f"avatar{owner}"]["expLevel"],75)
                equipment=battle[f"deck{owner}"]
                self.assertEqual(equipment["sc"][0]["l"],TOWERS[tower])
                self.assertEqual([(r["d"], r["l"]) for r in equipment["sp"]],
                                 [(c,CARDS[c]["level"]) for c in ids])

    @unittest.skipUnless(LEVEL == 16, "仅限 16.635.1 底包")
    def test_flex_slot_evolution_hero_and_explicit_basic_reach_both_decks(self):
        base = [26000000, 26000014, 26000018, 28000001, 28000000, 26000003, 26000001, 26000005]
        for card, form in ((26000001, 1), (26000018, 2), (26000018, 0)):
            with self.subTest(card=card, form=form):
                cards = base.copy()
                if card != cards[2]:
                    k = cards.index(card)
                    cards[2], cards[k] = cards[k], cards[2]
                deck = dict(cards=cards, forms=[CARDS[c]["forms"] for c in cards],
                            active=[1, 2, form, 0, 0, 0, 0, 0])
                battle = json.loads(create_match(json.dumps(deck), "general"))["battle"]
                for player in (0, 1):
                    native = battle[f"deck{player}"]
                    self.assertEqual(native["sp"][2]["d"], card)
                    self.assertEqual(native["sp"][2].get("el", 0), form)
                    self.assertEqual(native["cf"].get(CARDS[card]["name"], 0), form)
                self.assertEqual(battle["deck0"], battle["deck1"])

    def test_unsupported_form_and_incomplete_deck_rejected(self):
        cards=[26000000,26000001,26000005,28000001,28000000,26000003,26000014,26000018]
        for value in (cards[:-1],cards[:7]+cards[:1],{"cards":cards,"forms":[4]*8}):
            with self.assertRaises(ValueError): create_match(json.dumps(value),"general")

if __name__=="__main__": unittest.main()
