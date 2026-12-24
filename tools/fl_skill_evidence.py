"""从已归档的原生决策记录独立核对施法、觉醒、落点与出牌时刻。"""
from collections import defaultdict
from hashlib import sha256

import numpy as np
import orjson
import zstandard


def actions(path, game):
    proof = game["native"]
    data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    if sha256(data).hexdigest() != proof["jsonl_sha256"]:
        raise ValueError("原始决策记录摘要不符")
    lines = data.splitlines()
    configured = orjson.loads(lines[0])
    end = orjson.loads(lines[-1])["status"]
    if (configured["seed"] != game["seed"] or end["worldResultRaw"] != proof["result_raw"]
            or end["tick"] != game["ticks"] or end["matchSha256"] != proof["match_sha256"]):
        raise ValueError("首尾记录与对局不符")
    counts = [[0, 0, 0, 0], [0, 0, 0, 0]]
    seen = {}
    pending = []
    previous = None
    for line in lines[1:-1]:
        row = orjson.loads(line)
        if row["type"] == "action":
            pending.append(row)
            continue
        frame = row["frame"]
        now = frame["ordinary"]
        if (frame["rndSeed"] != game["seed"] or frame["generation"] != proof["generation"]
                or frame["matchSha256"] != proof["match_sha256"]):
            raise ValueError("归档中途换局")
        for event in pending:
            rec, fields = event["receipt"], event["fields"]
            owner = rec["owner"]
            prev, curr = previous["players"][owner], now["players"][owner]
            tick = previous["tick"]
            if not rec["ok"] or rec["queuedTick"] != tick or rec["executeTick"] != tick+1:
                raise ValueError("原生请求时序不符")
            if fields[0] == -1:
                oid = fields[-1]
                ctrl, = prev["abilityRuntime"]
                obj, = [a for a in previous["objects"] if a.get("nativeObjectId") == oid]
                if (ctrl["championObjectIds"] != [oid] or ctrl["remainingChargesRaw"] != 1
                        or ctrl["remainingCooldownMs"] or ctrl["buttonState"] not in (2, 4)
                        or ctrl["elixirCost"] != 3 or prev["elixirRaw"] < 30000
                        or obj["owner"] != owner or obj["hp"] <= 0 or obj["dataGlobalId"] != 130283371):
                    raise ValueError("施法者或费用与请求不符")
                if (prev["elixirRaw"]-curr["elixirRaw"] <= 20000 or not any(
                        a["championObjectIds"] == [oid] and a["remainingChargesRaw"] == 0
                        for a in curr["abilityRuntime"] or [])):
                    counts[owner][3] += 1
                    continue
                counts[owner][0] += 1
                yield owner, "skill", tick, obj["x"], obj["y"], tick-seen[owner, oid]
            elif rec["formCode"] == 1:
                slot, card, x, y = fields[:4]
                h, = [v for v in prev["hand"] if v["handIndex"] == slot]
                if (h["deckSlot"] != rec["deckSlot"] or h["cardId"] != card or h["cardParameter"] & 15 != 1
                        or h["cost"] != rec["cost"] or h["cost"]*10000 > prev["elixirRaw"]):
                    raise ValueError("觉醒形态、手牌或费用不符")
                if any(v["deckSlot"] == h["deckSlot"] for v in curr["hand"]):
                    continue
                counts[owner][{0: 1, 2: 2}[h["deckSlot"]]] += 1
                yield owner, str(card), tick, x, y, None
        pending.clear()
        for player in now["players"]:
            for a in player["abilityRuntime"] or []:
                for oid in a["championObjectIds"]:
                    seen.setdefault((player["owner"], oid), now["tick"])
        previous = now
    if pending or not previous["ended"] or counts != [list(row[:4]) for row in game["skills"]]:
        raise ValueError("归档独立核对的动作数与训练场不一致")


def metrics(root, games):
    groups = {"trained": defaultdict(list), "baseline": defaultdict(list)}
    for game in games:
        path = root.with_name(root.name+".arena")/"traces"/game["native"]["trace"]
        for owner, key, tick, x, y, delay in actions(path, game):
            if not owner:
                x, y = 18000-x, 32000-y
            group = "trained" if owner == game["hog_owner"] else "baseline"
            groups[group][key].append((tick, x//1000, y//1000, delay))
    result = {}
    for name, records in groups.items():
        rows = result[name] = {}
        for key, samples in records.items():
            rows[key] = dict(count=len(samples), cells=len({(x,y) for _,x,y,_ in samples}),
                             time_seconds=np.percentile([t/20 for t,_,_,_ in samples], [10,50,90]).tolist())
            if key == "skill":
                rows[key]["after_first_seen_seconds"] = np.percentile(
                    [delay/20 for _,_,_,delay in samples], [10,50,90]).tolist()
    return result
