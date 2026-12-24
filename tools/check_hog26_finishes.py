"""在本地 FL16 训练场做火球消融。只比较原生轨迹中同一座塔的倒塔时点。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orjson
import torch
import zstandard

from native_runner.training.replay252k import (arena_runtime, batch_actor, batch_games, duel,
                                               reinforcement as rl, round_games, train, volume)
from tools.verify_replay252k_progress import audit_game


def evidence(directory, game, end):
    arena_runtime.verify_trace(directory, game)
    path = directory.with_name(directory.name + ".arena") / "traces" / game["native"]["trace"]
    frames, actions = {}, []
    for line in zstandard.ZstdDecompressor().decompress(path.read_bytes()).splitlines():
        row = orjson.loads(line)
        if row["type"] == "state":
            frame = row["frame"]["ordinary"]
            tick = frame["tick"]
            if tick > end:
                break
            objects = tuple((o["nativeObjectId"], o["owner"], o["cardId"], o["x"], o["y"], o["hp"])
                            for o in frame["objects"] if not o.get("null"))
            players = tuple((p["elixirRaw"], tuple(c["cardId"] for c in p["hand"])) for p in frame["players"])
            frames[tick] = (objects, players, frame["crownsRaw"])
        if row["type"] == "action" and row["receipt"]["queuedTick"] < end:
            actions.append((row["receipt"]["queuedTick"], row["receipt"]["owner"], row["fields"]))
    return frames, actions


def tower_hp(frame, target):
    return next((max(hp, 0) for oid, _, _, _, _, hp in frame[0] if oid == target), 0)


def candidates(evaluation, report, audit, spell):
    games = list(volume.read(evaluation, report["journal"], "duel-1.jsonl.gz"))
    for file, digest in sorted(audit["observations"].items()):
        path = evaluation / "observations" / file
        if train.digest(path) != digest:
            raise ValueError("原生决策记录被修改")
        with np.load(path) as data:
            info = data["info"]
        start = int(path.stem)
        for i in range(int(info[-1, 0]) // 2 + 1):
            game = games[start+i]
            us = game["hog_owner"]
            rows = info[(info[:, 0] // 2 == i) & (info[:, 7] > 0)]
            ours = rows[rows[:, 0] % 2 == us]
            for cast in ours[ours[:, 7] == spell]:
                tick = int(cast[9])
                frames, actions = evidence(evaluation, game, tick+50)
                towers = [oid for oid, side, card, x, _, hp in frames[tick][0]
                          if side != us and card == -1 and x in (3500, 14500) and hp > 0]
                for target in towers:
                    end = next((t for t, f in frames.items() if t > tick and not tower_hp(f, target)), None)
                    if end is None or np.any((ours[:, 9] > tick) & (ours[:, 9] < end)):
                        continue
                    yield game, rows[rows[:, 9] < end], tick, end, target


class RecordedActions:
    def __init__(self, width, group):
        self.width = width
        self.skills = False
        self.device = torch.empty((2 * width, batch_actor.INPUT_WORDS), dtype=torch.int32, device="cuda")
        self.policies = [SimpleNamespace(tactics=True)]
        self.outputs = np.zeros((7200 - 130, 2*width, 6), np.float32)
        # 相邻两局用完全相同的引擎输入，只从第二局移除本次火球。
        for i, (game, rows, tick, _, _) in enumerate(group):
            for row in rows:
                ours = row[0] % 2 == game["hog_owner"]
                lane = width * int(ours) + 2*i
                j = row[9] - 130
                self.outputs[j, lane, :2] = row[7:9]
                if not (ours and row[9] == tick):
                    self.outputs[j, lane+1, :2] = row[7:9]

    def start(self):
        self.step = 0

    def sample(self, field):
        if field.inputs is not self.device:
            raise ValueError("回放与逐拍局面缓冲区不一致")
        torch.cuda.current_stream(self.device.device).synchronize()
        self.step += 1
        return self.outputs[self.step-1]


def check(data, evaluation, out):
    if train.digest(data) != train.DATA_SHA:
        raise ValueError("卡表来源不符")
    with np.load(data) as raw:
        cards = raw["cards"].tolist()
    audit = json.loads((evaluation / "audit.json").read_text())
    report = json.loads((evaluation / "result.json").read_text())
    trials = list(candidates(evaluation, report, audit, cards.index("fireball")+1))
    if not trials:
        raise ValueError("没有符合条件的倒塔样本")
    out.mkdir()
    work = out.with_name(out.name + ".arena")
    results = []
    with ExitStack() as stack:
        env, runtime = rl.environment(work, stack=stack)
        round_games.preflight(env)
        if runtime != report["runtime"]:
            raise ValueError("训练场版本变化")
        (out / "arena-runtime.json").write_text(json.dumps(env.training_identity))
        arena = round_games.parallel_arena(out, env, runtime, cards)
        for offset in range(0, len(trials), arena.width//2):
            group = trials[offset:offset + arena.width//2]
            # 反事实诊断的尾批复制对照对，补位独立建局，只统计原始样本。
            padded = group + [group[-1]] * (arena.width // 2 - len(group))
            actor = RecordedActions(arena.width, padded)
            matches = batch_games.cross_matches([(duel.HOG, g["seed"]-1, (g["hog_owner"],)*2)
                                                  for g, *_ in padded])
            games, _, _ = arena.play(actor, matches)
            for game, (match, _) in zip(games, matches, strict=True):
                audit_game(out, game, env.training_identity["backend"], match)
            for i, (game, _, tick, end, target) in enumerate(group):
                actual, without = games[2*i:2*i+2]
                source, commands = evidence(evaluation, game, end)
                replay, actions = evidence(out, actual, end)
                control, reduced = evidence(out, without, end)
                us = game["hog_owner"]
                filtered = [c for c in commands if c[:2] != (tick, us)]
                if (source != replay or actions != commands or reduced != filtered
                        or len(filtered)+1 != len(commands)
                        or not any(c[:2] == (tick, us) and c[2][1] == duel.HOG[-2] for c in commands)
                        or any(control.get(t) != f for t, f in source.items() if t <= tick)):
                    raise ValueError("对照组的原生状态或双侧命令不一致")
                # 若原局在两个决策拍间结束，对照组使用紧随该时点的原生帧。
                after = next((t for t in control if t >= end), None)
                left = tower_hp(control[after], target) if after is not None else None
                results.append(dict(seed=game["seed"], owner=us, tick=tick, end=end, tower=target,
                                    before=tower_hp(source[tick], target), with_spell=tower_hp(replay[end], target),
                                    control_tick=after, without_spell=left, supported=bool(left and left > 0),
                                    actual=actual, control=without))
        env.check_reference()
    return dict(cases=len(results), supported=sum(r["supported"] for r in results), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "evaluation", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = check(**vars(args))
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    print(result["supported"], "/", result["cases"])
