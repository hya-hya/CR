"""Android-local bridge for the pinned Firstlight FAIR implementation."""
import json
import hashlib
from pathlib import Path

class CapturedNative:
    """Receives same-boundary raw snapshots; never creates or steps a native scene."""
    def __init__(self, capture):
        self.capture = capture
        self.public_card_play_events_from_combat_ring = isinstance(capture.get("rich"), dict)
    def create_native_match(self, match): return self.capture["ordinary"]
    def observe_atomic(self):
        if isinstance(self.capture.get("rich"), dict):
            return self.capture
        from types import SimpleNamespace
        from native_runner.rich_synth import synth_rich_snapshot
        ordinary = self.capture["ordinary"]
        gen = int(ordinary.get("generation") or self.capture.get("generation") or 1)
        return SimpleNamespace(ordinary=ordinary, snapshot=synth_rich_snapshot(ordinary, gen))
    def observe(self): return self.capture["ordinary"]

from fl_royale.duel_policy import DuelPolicy
from fl_royale.hog26_deck import STRIDE, TEACHER_FIRST, LIMIT
if __package__:
    from fl_royale.tools.local_collection import collection
    LEVEL, CARDS, TOWERS = collection(True)
else:
    from local_cards import CARDS, LEVEL, TOWERS


def policy_environment(native, match):
    if __package__:
        from fl_royale.tools.engine_profiles import V16
        ruleset_id = V16.ruleset_id
    else:
        from fl_royale.runtime_profile import RULESET_ID
        ruleset_id = RULESET_ID
    from native_runner.battle_env import BattleEnvV1
    from native_runner.match_factory import MatchConfig
    from native_runner.training.v4.factory import production_semantic_bundle
    bundle=production_semantic_bundle()
    capture = native.capture
    decks = [tuple(row["cardId"] for row in player["deck"]) for player in capture["ordinary"]["players"]]
    if LEVEL == 16:
        if __package__:
            from .local_v16 import LocalBattleEnv
        else:
            from local_v16 import LocalBattleEnv
    env_type = LocalBattleEnv if LEVEL == 16 else BattleEnvV1
    environment = env_type(native=native,
        card_catalog=bundle.native_card_catalog,semantic_subset_contract=bundle.semantic_subset_contract,
        ruleset_id=ruleset_id,
        include_native_digest=False)
    availability=[tuple(int(row.get("el",0)) for row in match["battle"][f"deck{owner}"]["sp"])
                  if match else (0,)*8 for owner in (0,1)]
    if match and any(tuple(row["d"] for row in match["battle"][f"deck{owner}"]["sp"])!=decks[owner] for owner in (0,1)):
        raise ValueError("Native deck differs from the configured local match")
    observations, _ = environment.reset(match_config=MatchConfig(deck0=decks[0],deck1=decks[1],king_tower_level=LEVEL,
        seed=match["rndSeed"] if match else 1, level_cap=LEVEL, minimum_card_level=LEVEL,
        deck0_form_availability=availability[0],deck1_form_availability=availability[1],
        tower_troop0_id=match["battle"]["deck0"]["sc"][0]["d"] if match else 159000000,
        tower_troop1_id=match["battle"]["deck1"]["sc"][0]["d"] if match else 159000000),
        options={"render_mode":"native-render","decision_ticks":STRIDE,"event_driven_decisions":False})
    return environment, observations


class MobileFair(DuelPolicy):
    def __init__(self, capture, actor=1, match=None, *, direct=False):
        self.native = CapturedNative(capture)
        self.environment, observations = policy_environment(self.native, match)
        if direct:
            self.actor = actor
            self.observation = observations[actor]
            return
        tensorizer = None
        if LEVEL == 16:
            if __package__:
                from .local_v16 import local_tensorizer
            else:
                from local_v16 import local_tensorizer
            tensorizer = local_tensorizer(self.environment.episode_config, actor)
        super().__init__(self.environment, observations, actor, tensorizer=tensorizer)

    def observe(self, capture):
        if int(capture["tick"]) != int(self.environment.raw_observation["tick"])+STRIDE:
            raise ValueError("Expected contiguous five-tick capture")
        self.native.capture = capture
        observations, *_ = self.environment.step({},record_trace=False,observation_owners=(self.actor,),policy_features_only=True)
        self.observation = observations[self.actor]
        self.batch = self.tensorizer.tensorize(self.observation)
        return self.batch

    def exercise_decoding(self):
        import numpy as np
        candidate=self.batch.candidates
        active=int(np.flatnonzero(candidate.mask.numpy()[0])[0])
        target=int(np.flatnonzero(candidate.placement.numpy()[0,active])[0])
        return self.decode({"gate":1,"micro_action_count":1,"candidate_index":[active,-1],
                           "candidate_uid":[int(candidate.uid[0,active]),-1],"target_cell":[target,-1],"delay_offset_bin":[0,-1]})

def prewarm():
    from native_runner.training.v4.factory import production_semantic_bundle
    from native_runner.rich_telemetry_adapter import load_default_effect_catalog
    from native_runner.timeline import load_game_mode_timeline
    production_semantic_bundle()
    load_default_effect_catalog()
    load_game_mode_timeline(72000006)
    return "ready"

def create_match(deck_json,ai_id,opponent_json="",default_deck="mirror"):
    from native_runner.match_factory import MatchConfig
    import secrets
    def decode(value):
        if isinstance(value,list): value={"cards":value,"forms":[0]*8,"choices":{}}
        if not isinstance(value, dict) or not isinstance(value.get("cards"), (list, tuple)) or not isinstance(value.get("forms"), (list, tuple)):
            raise ValueError("缺少卡组或形态")
        if any(type(i) is not int for i in value["cards"]):
            raise ValueError("卡牌编号必须为整数")
        cards=tuple(value["cards"])
        masks=tuple(value["forms"])
        if len(cards)!=8 or len(set(cards))!=8 or len(masks)!=8: raise ValueError("Incomplete local deck")
        if any(card not in CARDS or isinstance(mask,bool) or not isinstance(mask,int) or mask<0 or mask&~int(CARDS[card]["forms"])
               for card,mask in zip(cards,masks)): raise ValueError("Unsupported local card/form")
        names={CARDS[card]["name"] for card in cards}
        choices=value.get("choices",{})
        if not isinstance(choices,dict) or any(name not in names or type(form) is not int or form not in (1,2) for name,form in choices.items()): raise ValueError("Invalid form choice")
        # Home stores every unlocked form. A match equips only its native
        # Evo, Hero and flexible slots; FAIR's deck roles describe equipment.
        active=value.get("active")
        if active is None:
            active=[(1 if mask&1 else 0) if slot==0 else (2 if mask&2 else 0) if slot==1 else
                    (1 if mask&1 else 2 if mask&2 else 0) if slot==2 else 0
                    for slot,mask in enumerate(masks)]
        if not isinstance(active,(list,tuple)) or len(active)!=8 or any(type(form) is not int or form not in (0,1,2) or form and not masks[slot]&(1<<(form-1))
                                 for slot,form in enumerate(active)):
            raise ValueError("Invalid equipped form")
        if active[0] not in (0,1) or active[1] not in (0,2) or any(active[3:]):
            raise ValueError("Equipped form is outside a native special slot")
        equipped=tuple((1<<(form-1)) if form else 0 for form in active)
        choices={str(CARDS[card]["name"]):form for card,form in zip(cards,active) if form}
        tower=value.get("tower",159000000)
        if isinstance(tower,bool) or not isinstance(tower,int) or tower not in TOWERS:
            raise ValueError("Unsupported local tower troop")
        return cards,equipped,choices,tower
    player=json.loads(deck_json)
    human=decode(player)
    if ai_id == "hog26_tactics" or (not opponent_json and default_deck == "hog26"):
        from fl_royale.hog26_deck import DECK, FORMS
        if ai_id == "hog26_tactics" and LEVEL != 16:
            raise ValueError("速猪局势模型要求 FL16 速猪卡组")
        enemy=decode({"cards":DECK, "forms":FORMS, "active":FORMS})
    elif opponent_json:
        enemy=decode(json.loads(opponent_json))
    elif default_deck == "mirror": enemy=human
    else: raise ValueError("未知的模型卡组")
    payload=MatchConfig(deck0=human[0],deck1=enemy[0],deck0_form_availability=human[1],deck1_form_availability=enemy[1],
        tower_troop0_id=human[3],tower_troop1_id=enemy[3],
        seed=secrets.randbelow(2000000000)+1,king_tower_level=LEVEL,level_cap=LEVEL,minimum_card_level=LEVEL,
        owner0_name="Local Human",owner1_name=ai_id).to_replay_dict()
    for owner,deck in enumerate((human,enemy)):
        if LEVEL == 16:
            battle = payload["battle"]
            # 经验等级 75 起国王塔达到 16 级，塔等级与账号经验等级分别写入。
            battle[f"avatar{owner}"]["expLevel"] = 75
            equipment = battle[f"deck{owner}"]
            for row in equipment["sp"]:
                row["l"] = CARDS[row["d"]]["level"]
            equipment["sc"][0]["l"] = TOWERS[deck[3]]
        if deck[2]: payload["battle"][f"deck{owner}"]["cf"]=deck[2]
    if isinstance(player,dict) and "cosmetics" in player:
        # Cosmetics belong to the human profile, independently of AI deck copies.
        for field in ("em","sk","bn"):
            if field in player["cosmetics"]:
                payload["battle"]["hbd"][0][field]=player["cosmetics"][field]
    return json.dumps(payload,separators=(",",":"))

class DeviceNative(CapturedNative):
    def __init__(self,generation,runtime):
        self.generation=generation
        self.runtime=runtime
        text=runtime.nextFrame(generation,0)
        if text is None: raise RuntimeError("Initial native frame unavailable")
        super().__init__(json.loads(str(text)))
    def observe(self):
        text=self.runtime.nextFrame(self.generation,int(self.capture["tick"])+STRIDE)
        if text is None: raise RuntimeError("Native frame stream ended before result")
        self.capture=json.loads(str(text))
        return self.capture["ordinary"]
    def queue_hand_action_at(self,action,*,execute_tick=None,execute_in_ticks=None,clamp_late=False):
        observed=int(self.capture["tick"])
        due=execute_tick if execute_tick is not None else observed+int(execute_in_ticks)
        if action.owner!=1: raise ValueError("AI 仅可控制对手一侧")
        hand=self.capture["ordinary"]["players"][action.owner]["hand"]
        card=next(row["cardId"] for row in hand if row["handIndex"]==action.hand_index)
        receipt=json.loads(str(self.runtime.queueAction(self.generation,observed,due,action.hand_index,card,action.x,action.y,False,0,0)))
        if not receipt.get("ok"): raise RuntimeError(receipt)
        if receipt.get("formCode"):
            from java import jclass
            jclass("android.util.Log").i("FirstlightLocal", "特殊形态入队 " + json.dumps(receipt, separators=(",",":")))
        if getattr(self,"replay",None) is not None:
            self.replay.pending[card]=(receipt["executeTick"],action.x,action.y)
        return receipt
    def queue_ability_action_at(self,action,*,execute_in_ticks):
        from native_runner.native_types import RunnerError
        observed=int(self.capture["tick"])
        if action.owner!=1: raise ValueError("AI may only control owner 1")
        receipt=json.loads(str(self.runtime.queueAction(self.generation,observed,observed+execute_in_ticks,-1,0,0,0,True,action.object_index,action.secondary_index)))
        if not receipt.get("ok"): raise RunnerError("could not resolve one ready native champion ability source")
        return receipt

def run_device_match(generation,schema_json,match_json):
    from java import jclass
    import time
    runtime=jclass("com.firstlight.offline.LocalBattleRuntime")
    native=DeviceNative(generation,runtime)
    schema=json.loads(schema_json)
    tactics = schema["opponentId"] == "hog26_tactics"
    adapter=MobileFair(native.capture,match=json.loads(match_json),direct=tactics)
    adapter.native=native
    adapter.environment.native=native
    replay=None
    if tactics:
        from replay_policy import Hog26Policy
        replay = Hog26Policy.load(schema["apkPath"])
        native.replay = replay
    decisions=0
    seen_plays=set()
    seen_forms=set()
    log=jclass("android.util.Log")
    plays=[0,0]
    start=time.perf_counter()
    while not adapter.observation.terminal.ended:
        if not tactics:
            adapter.batch=adapter.tensorizer.tensorize(adapter.observation)
        tick=adapter.observation.tick
        actions={}
        if replay is not None:
            raw = native.capture["ordinary"]
            if raw["tick"] != tick or native.public_card_play_events_from_combat_ring:
                raise ValueError("回放策略需要同拍原生内存观测")
            board = replay.observe_board(raw)
            action = replay.native_action(adapter.observation, board, raw["players"][1]["elixirRaw"])
            from native_runner.native_types import AbilityAction
            if isinstance(action, AbilityAction):
                receipt = native.queue_ability_action_at(action, execute_in_ticks=1)
                log.i("FirstlightLocal", f"火枪手技能请求 tick={tick} receipt={receipt}")
                # 此命令不消耗手牌，继续读取下一决策拍；不重复入队。
                decisions += 1
            else:
                actions = {1: (action,)}
                decisions += 1
            if tick % 100 == 0 or getattr(action, "hand_slot", None) is not None:
                tracking = json.dumps(replay.opponent.summary(), separators=(",", ":"))
                log.i("FirstlightLocal", f"Hog26 tick={tick} history={replay.count-1} actions={replay.used} "
                      f"public_enemy_cells={replay.public_enemy_cells} opponent={tracking}")
        elif TEACHER_FIRST <= tick < LIMIT:
            inputs=adapter.ordered_inputs(schema)
            decision=json.loads(str(runtime.infer(generation,tick,inputs)))
            decoded=adapter.decode(decision)
            actions={1:decoded.actions}
            decisions+=1
        observations,*_=adapter.environment.step(actions,record_trace=False,observation_owners=(1,),policy_features_only=True)
        adapter.observation=observations[1]
        # Native consume/spawn records attest the form actually used. These
        # diagnostics never become model inputs or a source of game authority.
        rich_raw = native.capture.get("rich")
        if isinstance(rich_raw, dict) and isinstance(rich_raw.get("combatEvents"), dict):
            if replay is not None:
                replay.observe(rich_raw["combatEvents"].get("events", ()))
            for event in rich_raw["combatEvents"].get("events", ()):
                context=event.get("deploymentContext")
                identity=(event.get("stateEpoch"),event["sequence"])
                if context and event["kind"] in ("card_play","spawn") and identity not in seen_forms:
                    seen_forms.add(identity)
                    if context.get("formCode",0):
                        log.i("FirstlightLocal","Native form "+json.dumps({"generation":generation,"kind":event["kind"],
                            "tick":event["tick"],"owner":context["owner"],"card":context["playedCardGlobalId"],
                            "form":context["formCode"],"object":event["target"].get("nativeObjectId")},separators=(",",":")))
        for owner in (0,1):
            for event in adapter.environment.deployment_timing_events(owner):
                if event["kind"]=="card_play" and event["nativeEventId"] not in seen_plays:
                    seen_plays.add(event["nativeEventId"])
                    plays[owner]+=1
                    runtime.recordNativePlay(generation,owner,event["tick"],event["cardId"])
    return json.dumps({"generation":generation,"tick":adapter.observation.tick,"decisions":decisions,
                       "replay_actions":replay.used if replay else 0,"native_plays":plays,"seconds":time.perf_counter()-start})

def validate_capture_directory(directory):
    paths=sorted(Path(directory).glob("tick-*.json"))
    adapter=MobileFair(json.loads(paths[0].read_text()))
    for path in paths[1:]:
        batch=adapter.observe(json.loads(path.read_text()))
    return {"frames": len(paths),"last_tick":adapter.observation.tick,"entities":len(adapter.observation.entities)}

def verify_device_frames(directory):
    import time
    root=Path(directory)
    expected=json.loads((root/"reference.json").read_text())
    schema=json.loads((root/"schema.json").read_text())
    paths=sorted(root.glob("tick-*.json"))
    start=time.perf_counter()
    adapter=MobileFair(json.loads(paths[0].read_text()))
    initialized=time.perf_counter()-start
    durations=[]
    for path, reference in zip(paths[1:],expected,strict=True):
        start=time.perf_counter()
        adapter.observe(json.loads(path.read_text()))
        hashes=[hashlib.sha256(value).hexdigest() for value in adapter.ordered_inputs(schema)]
        if hashes != reference["sha256"]:
            raise AssertionError(f"Android tensor parity failed at {adapter.observation.tick}")
        adapter.exercise_decoding()
        durations.append((time.perf_counter()-start)*1000)
    durations.sort()
    return json.dumps({"passed":True,"frames":len(durations),"tensors":len(durations)*89,
                       "init_seconds":initialized,"median_ms":durations[len(durations)//2],
                       "p95_ms":durations[int(len(durations)*.95)-1],"maximum_ms":max(durations)})

def smoke():
    from native_runner.battle_env import BattleEnvV1
    from native_runner.training.v4.tensorizer import UniversalObservationTensorizerV4
    from native_runner.card_specs import build_card_catalog
    return json.dumps({"ready": True, "catalog_cards": len(build_card_catalog().specs)})
