"""在隔离的移动语义环境中验证 25 万场模型与 V4 解码器。"""
import json
import subprocess
import sys
from unittest import TestCase

from fl_royale.tools.test_stock_pipeline import ASSETS, STAGE, _native_capture_fixture


class ReplayIntegrationTest(TestCase):
    def test_replay_deploy(self):
        setup = f"""
import json, sys
sys.path.insert(0, {str(STAGE)!r})
import mobile_fair
deck = [26000000,26000001,26000005,28000001,28000000,26000003,26000014,26000018]
match=json.loads(mobile_fair.create_match(json.dumps(deck),"firstlight_hog26_legacy","","mirror"))
"""
        match = json.loads(subprocess.check_output([sys.executable, "-c", setup + "print(json.dumps(match))"]))
        payload = [match, *[_native_capture_fixture(match, tick) for tick in (125, 130)]]
        script = setup + f"""
import numpy as np
from replay_policy import ReplayPolicy
with np.load({str(ASSETS / "models/hog26_tactics/replay.npz")!r}, allow_pickle=False) as data:
    model=ReplayPolicy(data)
assert "deck.0.weight" in model.w and "deck.2.weight" in model.w
assert "placement.cell.weight" in model.w and "placement.grid.weight" in model.w
assert np.isfinite(model.card_scores(2)).all()
match, initial, frame=json.load(sys.stdin)
adapter=mobile_fair.MobileFair(initial,match=match)
c=adapter.observe(frame).candidates
model.rng=np.random.default_rng(42)
board=model.observe_board(frame["ordinary"])
assert not model.decide(adapter,None,100000)["gate"]
for _ in range(1024):
    chosen=model.decide(adapter,board,frame["ordinary"]["players"][1]["elixirRaw"])
    if chosen["gate"]:
        break
assert model.used==1
j=chosen["candidate_index"][0]
assert c.mask[0,j] and c.variant[0,j]==0 and c.cost[0,j] <= c.elixir[0]+1e-6
assert np.asarray(c.placement[0,j]).reshape(-1)[chosen["target_cell"][0]]
assert len(adapter.decode(chosen).actions)==1
adapter.close()
"""
        subprocess.run([sys.executable, "-c", script], input=json.dumps(payload), text=True, check=True)

    def test_full_level_mirror_with_new_card_and_forms(self):
        setup = f"""
import json,sys
sys.path.insert(0, {str(STAGE)!r})
import mobile_fair
"""
        match = json.loads(subprocess.check_output([sys.executable, "-c", setup + """
if mobile_fair.LEVEL != 16:
    print("null")
else:
    cards=[26000085,26000023,26000042,26000107,28000000,26000003,26000014,26000018]
    deck=dict(cards=cards, forms=[mobile_fair.CARDS[c]["forms"] for c in cards],
              active=[1,2,2,0,0,0,0,0])
    print(mobile_fair.create_match(json.dumps(deck),"firstlight_hog26_legacy"))
"""]))
        if not match:
            self.skipTest("仅限 16.635.1 底包")
        frames = [_native_capture_fixture(match, tick) for tick in (85, 90)]
        script = setup + """
import numpy as np
match,initial,frame=json.load(sys.stdin)
adapter=mobile_fair.MobileFair(initial,match=match)
c=adapter.observe(frame).candidates
catalog=adapter.tensorizer.catalog
ids=[catalog.raw_card_id(int(c.visible_card_vocab_id[0,i])) for i in range(c.mask.shape[1])]
j=ids.index(26000107)
assert c.mask[0,j] and c.cost[0,j]==4
target=int(np.flatnonzero(c.placement[0,j])[0])
action=adapter.decode(dict(gate=1,micro_action_count=1,candidate_index=[j,-1],
    candidate_uid=[int(c.uid[0,j]),-1],target_cell=[target,-1],delay_offset_bin=[0,-1]))
assert len(action.actions)==1
adapter.close()
"""
        subprocess.run([sys.executable,"-c",script],input=json.dumps([match,*frames]),text=True,check=True)

    def test_furnace_unsigned_entity_ids(self):
        setup = f"""
import json,sys
sys.path.insert(0, {str(STAGE)!r})
import mobile_fair
"""
        match = json.loads(subprocess.check_output([sys.executable, "-c", setup + """
deck=[27000010,26000001,26000005,28000001,28000000,26000003,26000014,26000018]
print(mobile_fair.create_match(json.dumps(deck),"firstlight_hog26_legacy") if mobile_fair.LEVEL==16 else "null")
"""]))
        if not match:
            self.skipTest("仅限 16.635.1 底包")
        frames = [_native_capture_fixture(match, tick) for tick in (85, 90)]
        for frame in frames:
            # 端上探针只发送普通帧，由移动端按原生编号解析普通和觉醒烈焰熔炉。
            del frame["rich"]
            raw = frame["ordinary"]
            for owner, gid in enumerate((4162986129, 3493463885)):
                slot = len(raw["objects"])
                raw["objects"].append(dict(slot=slot, nativeObjectId=5000000+slot,
                    objectIndex=100+slot, secondaryIndex=0, owner=owner,
                    cardId=27000010, dataGlobalId=gid, x=9000, y=11000+owner*10000,
                    targetX=9000, targetY=16000, hp=900, maxHp=900))
            raw["count"] = raw["returned"] = len(raw["objects"])
        script = setup + """
from native_runner.rich_synth import _resolve_data_gid
match,initial,frame=json.load(sys.stdin)
for obj in frame["ordinary"]["objects"][-2:]:
    assert _resolve_data_gid(obj)==obj["dataGlobalId"]
adapter=mobile_fair.MobileFair(initial,match=match)
assert adapter.observe(frame).candidates.mask.any()
adapter.close()
"""
        subprocess.run([sys.executable, "-c", script], input=json.dumps([match,*frames]), text=True, check=True)

    def test_hog26_tactics_mobile(self):
        setup = f"""
import json,sys
sys.path.insert(0, {str(STAGE)!r})
import mobile_fair, numpy as np
from replay_policy import Hog26Policy
"""
        match = json.loads(subprocess.check_output([sys.executable, "-c", setup + """
deck = [26000000,26000001,26000005,28000001,28000000,26000003,26000014,26000018]
print(mobile_fair.create_match(json.dumps(deck), "hog26_tactics", json.dumps(deck), "hog26"))
"""]))
        enemy = match["battle"]["deck1"]
        self.assertEqual([row["d"] for row in enemy["sp"]],
                         [27000000,26000014,26000010,26000021,28000000,26000038,26000030,28000011])
        self.assertEqual(enemy["sc"][0]["d"], 159000000)
        self.assertEqual([row.get("el", 0) for row in enemy["sp"]], [1,2,1,0,0,0,0,0])
        self.assertEqual(enemy["cf"], {"Cannon":1,"Musketeer":2,"Skeletons":1})
        self.assertEqual([row["l"] for row in enemy["sp"]], [15,13,15,13,13,13,15,7])
        frames = [_native_capture_fixture(match, t) for t in (125, 130, 135)]
        for frame in frames:
            del frame["rich"]
            for tower in frame["ordinary"]["objects"]:
                tower["cardId"] = -1
            for card in frame["ordinary"]["players"][1]["hand"]:
                # 第一轮为普通加农炮和骷髅兵，另测觉醒就绪的原生选择。
                forms = (1,2,1,0) if frame["tick"] == 135 else (0,2,0,0)
                card["cardParameter"] |= forms[card["deckSlot"]]
        script = setup + f"""
with np.load({str(ASSETS / "models/hog26_tactics/replay.npz")!r}, allow_pickle=False) as data:
    model=Hog26Policy(data)
model.rng=np.random.default_rng(123)
match,initial,frame,next_frame=json.load(sys.stdin)
import local_v16
from native_runner.contracts import ActionKind
def forbidden(*args,**kwargs):
    raise AssertionError("独立速猪不允许调用 V4")
local_v16.local_tensorizer=forbidden
mobile_fair.MobileFair.decode=forbidden
adapter=mobile_fair.MobileFair(initial,match=match,direct=True)
assert not hasattr(adapter,"tensorizer")
from native_runner.timeline import load_game_mode_timeline
model.enable_opponent_tracking(mobile_fair.CARDS,load_game_mode_timeline(72000006).timeline)
assert model.observe_board(initial["ordinary"]) is None
for capture in (frame,next_frame):
    adapter.native.capture=capture
    observations,*_=adapter.environment.step({{}},record_trace=False,observation_owners=(1,),policy_features_only=True)
    obs=observations[1]
    board=model.observe_board(capture["ordinary"])
    assert board.shape==(82,) and list(board[6:12])==[7728,4858,4858]*2
    assert list(board[2:6])==[model.cards[i] for i in model.deck[:4]]
    assert model.native_action(obs,board,0).kind == ActionKind.WAIT
    expected = [1,2,1,0] if obs.tick == 135 else [0,2,0,0]
    assert [obs.action_mask.placement_masks[str(i)]["form_code"] for i in range(4)] == expected
tracker = model.opponent
available = list(board[2:6])
before = model.scores(board, 100000, available)
tracker.update(135, [(26000000,False)], 4)
after_card = model.scores(board, 100000, available)
assert not np.allclose(before[2], after_card[2])
tracker.upper_raw = 0
after_elixir = model.scores(board, 100000, available)
assert not np.allclose(after_card[2], after_elixir[2])
model.enable_opponent_tracking(mobile_fair.CARDS,load_game_mode_timeline(72000006).timeline)
# 固定选取网络评分最高的合法普通牌，独立验证动作解码。
def pick_legal(scores, context):
    card = int(np.argmax(scores[2:])) + 2
    assert np.isfinite(scores[card])
    return card
model.sample_joint = pick_legal
action=model.native_action(obs,board,next_frame["ordinary"]["players"][1]["elixirRaw"])
assert action.kind==ActionKind.PLAY_CARD and model.used==1 and action.owner==1
x,y=action.target_grid
assert obs.action_mask.hand_slots[action.hand_slot]
assert obs.action_mask.placement_masks[str(action.hand_slot)]["row_major"][y][x]
# 分别选中每张特殊牌，验证动作可以通过原生环境的最终落点检查。
from dataclasses import replace
for slot in range(3):
    only=replace(obs.action_mask,hand_slots=tuple(i==slot for i in range(4)))
    action=model.native_action(replace(obs,action_mask=only),board,70000)
    assert action.kind==ActionKind.PLAY_CARD and action.hand_slot==slot
    adapter.environment._validate_action(action,next_frame["ordinary"],mask=obs.action_mask)
bad=dict(obs.action_mask.placement_masks)
bad["0"]=dict(bad["0"],form_code=2)
try:
    model.native_action(replace(obs,action_mask=replace(obs.action_mask,placement_masks=bad)),board,70000)
except ValueError:
    pass
else:
    raise AssertionError("加农炮不能使用英雄形态")
try:
    model.observe_board(next_frame["ordinary"])
except ValueError:
    pass
else:
    raise AssertionError("重复帧没有拒绝")
"""
        subprocess.run([sys.executable, "-c", script], input=json.dumps([match, *frames]), text=True, check=True)


class PublicOpponentPlacementTest(TestCase):
    def _policy(self):
        from fl_royale.on_device.python.replay_policy import Hog26Policy
        model = object.__new__(Hog26Policy)
        model.cards = {26000000: 2, 26000001: 3, 28000000: 4}
        model.enemy_object_ids = None
        model.enemy_recent_cells = {}
        model.public_enemy_cells = 0
        model.previous = {}
        model.pending = {}
        model.records = []
        model.append = lambda *record: model.records.append(record)
        return model

    @staticmethod
    def _object(oid, card=26000000, x=4500, y=7500, **overrides):
        return dict({"nativeObjectId": oid, "cardId": card, "x": x, "y": y, "owner": 0,
                     "hp": 200, "maxHp": 200}, **overrides)

    @staticmethod
    def _players(played=False, card=26000000):
        cards = (26000001, 26000002, 26000003, 26000004)
        slots = list(range(1, 5)) if played else list(range(4))
        cards = cards if played else (card, *cards[:3])
        return [{"owner": 0, "hand": [{"deckSlot": s, "cardId": c} for s, c in zip(slots, cards)]}]

    def _observe(self, model, tick, objects, *, played=False, card=26000000):
        model.observe_rotation(self._players(played, card), tick, model._visible_enemy_deployments(objects, tick))

    def test_pair_only_after_the_card_rotates(self):
        model = self._policy()
        self._observe(model, 130, [])
        self._observe(model, 135, [self._object(1)])
        self.assertEqual(model.records, [])
        self._observe(model, 140, [self._object(1, x=9500, y=15500)], played=True)
        self.assertEqual(model.records, [(2, 1, 576 - (4 + 18 * 7), 140)])
        self.assertEqual(model.public_enemy_cells, 1)

    def test_unknown_or_ambiguous_cells_do_not_replace_the_card(self):
        cases = {
            "no spawn": ([], []),
            "already present": ([self._object(1)], [self._object(1)]),
            "invisible": ([], [self._object(1, invisibleCount=1)]),
            "not enemy": ([], [self._object(1, owner=1)]),
            "different card": ([], [self._object(1, card=26000001)]),
            "ambiguous": ([], [self._object(1), self._object(2, x=10500)]),
        }
        for label, (before, after) in cases.items():
            with self.subTest(label=label):
                model = self._policy()
                self._observe(model, 130, before)
                self._observe(model, 135, after, played=True)
                self.assertEqual(model.records, [(2, 1, 0, 135)])
                self.assertEqual(model.public_enemy_cells, 0)

    def test_spell_without_public_deployment_keeps_card_only(self):
        model = self._policy()
        self._observe(model, 130, [], card=28000000)
        self._observe(model, 135, [], played=True, card=28000000)
        self.assertEqual(model.records, [(4, 1, 0, 135)])

    def test_tracker_only_receives_rotated_cards(self):
        from collections import deque
        from native_runner.timeline import load_game_mode_timeline

        model = self._policy()
        model.public_events = deque([(0, 0)] * 8, maxlen=8)
        model.enable_opponent_tracking({26000000: {"cost": 3}}, load_game_mode_timeline(72000006).timeline)
        self._observe(model, 5, [])
        self.assertEqual(model.opponent.revealed, set())
        self.assertEqual(model.opponent.unseen, 8)
        self._observe(model, 100, [], played=True)
        self.assertEqual(model.opponent.revealed, {26000000})
        self.assertEqual(model.opponent.unseen, 7)
        self.assertEqual(model.opponent.hand_size, 4)
        self.assertEqual(list(model.opponent.recent), [2])


class OpponentTrackingTest(TestCase):
    def _tracker(self):
        from fl_royale.on_device.python.opponent_tracking import OpponentTracker
        from native_runner.timeline import load_game_mode_timeline

        costs = {26000000: 3, 26000003: 5, 26000009: 8, 27000007: 6}
        tracker = OpponentTracker({card: i for i, card in enumerate(costs, 2)},
                                  {card: {"cost": cost} for card, cost in costs.items()},
                                  load_game_mode_timeline(72000006).timeline)
        tracker.update(0, [], 4)
        return tracker

    def test_elixir_cap_rate_boundaries_and_rotation(self):
        tracker = self._tracker()
        self.assertEqual(tracker.upper_raw, 60000)
        tracker.update(2395, [], 4)
        self.assertEqual(tracker.upper_raw, 100000)
        tracker.update(2405, [(26000000, False)], 4)
        self.assertEqual(tracker.upper_raw, 70000 + 5 * (179 + 358))
        self.assertEqual(tracker.cycling, {26000000: 3})
        tracker.update(2410, [(26000003, False), (26000009, False)], 4)
        self.assertEqual(list(tracker.recent), [0, 0, 2])
        self.assertEqual(tracker.cycling[26000000], 1)
        tracker.update(2415, [(27000007, False)], 4)
        self.assertNotIn(26000000, tracker.cycling)
        self.assertEqual(tracker.upper_raw, 100000)
        tracker.update(2420, [], None)
        self.assertIsNone(tracker.unseen)
        self.assertEqual(list(tracker.recent), [])

    def test_constraints_enter_learned_belief_slots(self):
        import numpy as np

        tracker = self._tracker()
        tracker.update(100, [(26000000, False)], 4)
        prior = np.full((7, 6), 1 / 6, np.float32)
        result = tracker.condition(prior)
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=2e-7)
        self.assertEqual(result[0, 2], 1)
        self.assertTrue((result[4:, 1:3] == 0).all())
        self.assertEqual(result[4, 4], 0)
        tracker.update(240, [], 4)
        self.assertGreater(tracker.condition(prior)[6, 4], result[6, 4])
