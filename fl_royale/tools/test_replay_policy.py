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
match=json.loads(mobile_fair.create_match(json.dumps(deck),"replay252k","","mirror"))
"""
        match = json.loads(subprocess.check_output([sys.executable, "-c", setup + "print(json.dumps(match))"]))
        payload = [match, *[_native_capture_fixture(match, tick) for tick in (85, 90)]]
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
i=int(np.flatnonzero(c.mask[0])[0])
d=dict(gate=1,micro_action_count=1,candidate_index=[i,-1],candidate_uid=[int(c.uid[0,i]),-1],
       target_cell=[0,-1],delay_offset_bin=[0,-1])
assert model.choose(adapter,dict(d,micro_action_count=0))['micro_action_count']==0
chosen=model.choose(adapter,d)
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
    print(mobile_fair.create_match(json.dumps(deck),"replay252k"))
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
print(mobile_fair.create_match(json.dumps(deck),"replay252k") if mobile_fair.LEVEL==16 else "null")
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
                         [26000021,26000038,26000030,26000010,26000014,27000000,28000000,28000011])
        self.assertEqual(enemy["sc"][0]["d"], 159000000)
        self.assertFalse(any(row.get("el") for row in enemy["sp"]))
        frames = [_native_capture_fixture(match, t) for t in (125, 130, 135)]
        for frame in frames:
            del frame["rich"]
            for tower in frame["ordinary"]["objects"]:
                tower["cardId"] = -1
        script = setup + f"""
with np.load({str(ASSETS / "models/hog26_tactics/replay.npz")!r}, allow_pickle=False) as data:
    model=Hog26Policy(data)
model.rng=np.random.default_rng(123)
match,initial,frame,next_frame=json.load(sys.stdin)
adapter=mobile_fair.MobileFair(initial,match=match)
assert model.observe_board(initial["ordinary"]) is None
c=adapter.observe(frame).candidates
board=model.observe_board(frame["ordinary"])
assert board.shape==(82,) and list(board[6:12])==[7728,4858,4858]*2
assert list(board[2:6])==[model.cards[i] for i in model.deck[:4]]
wait=model.decide(adapter,board,0)
assert not wait["gate"] and len(adapter.decode(wait).actions)==1
adapter.observe(next_frame)
board=model.observe_board(next_frame["ordinary"])
# 测试解码需要一次有效采样，不能要求任何局面七费必出。
for _ in range(1024):
    decision=model.decide(adapter,board,70000)
    if decision["gate"]:
        break
assert decision["gate"] and model.used==1
j=decision["candidate_index"][0]
assert np.asarray(adapter.batch.candidates.placement[0,j]).reshape(-1)[decision["target_cell"][0]]
assert len(adapter.decode(decision).actions)==1
adapter.close()
try:
    model.observe_board(next_frame["ordinary"])
except ValueError:
    pass
else:
    raise AssertionError("重复帧没有拒绝")
"""
        subprocess.run([sys.executable, "-c", script], input=json.dumps([match, *frames]), text=True, check=True)
