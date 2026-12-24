"""FL16 独立纯自博弈后训练。每轮一次满并发 PPO 和一次满并发冻结对手换边。"""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
import re
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from fl_royale.hog26_deck import DECK, FORMS
from fl_royale.models import read_catalog
from tools.fl_skills_report import report as progress_report
from fl_royale.tools.local_collection import collection
from native_runner.match_factory import MatchConfig
from native_runner.training.replay252k import (
    arena_runtime, batch_games, duel, neural, reinforcement as rl, round_games, skills, train, volume,
)

BASELINE = read_catalog().select("hog26_tactics")
PARENT = BASELINE.checkpoint
SHA = BASELINE.sha256
WIDTH = volume.ARENA_GAMES
SEED = 18122026
EVO = tuple(i for i, c in collection(True)[1].items() if c["forms"] & 1)
HOG = DECK, FORMS


def schedule(cards, step, *, evaluation=False):
    """排程只设定初始卡组；每张觉醒牌都分配给学习方，交叉对战固定种子换边。"""
    if len(EVO) != 43 or WIDTH != 1024:
        raise ValueError("原生卡表或并发配额变化")
    rng = np.random.default_rng([SEED, step])
    pool = duel.pool(cards)
    candidates = {c: [d for d in pool if c in d] for c in EVO}
    order = rng.permutation(EVO).tolist()
    # 最初五轮用原有卡池。之后在开局前增加不同平均费用的随机组合，
    # 每张觉醒牌机会相同。对战期间没有改牌、动作重排或卡牌指定奖励。
    diverse = step >= 10 and not evaluation
    if diverse:
        catalog = collection(True)[1]
        ids = sorted({c for d in pool for c in d})
        bands = [[c for c in ids if catalog[c]["cost"] >= cost] for cost in (4, 5)]


    def deck(i):
        first = order[i % len(order)]
        options = candidates[first]
        if diverse and rng.integers(3) == 0:
            band = bands[rng.integers(2)]
            other = rng.choice([c for c in band if c != first], size=7, replace=False).tolist()
        else:
            other = [c for c in options[rng.integers(len(options))] if c != first]
        rng.shuffle(other)
        second = next((c for c in other if c in candidates), None)
        if second:
            other.remove(second)
            other.insert(1, second)
        return (first, *other), (1, 0, int(second is not None), 0, 0, 0, 0, 0)

    matches = []
    cross = step % 2 == 1
    for i in range(WIDTH // (2 if cross else 1)):
        a = HOG if i % 2 == 0 else deck(i)
        b = HOG if i % 4 in (0, 1) else deck(i + WIDTH)
        # 奇数乘子在 2^31 环上是一一映射。每阶段分配互不重叠的种子段。
        seed = ((step * WIDTH + i) * 1103515245 + SEED) % 2**31
        if not seed:
            raise ValueError("本段包含零种子")
        for owner in ((0, 1) if cross else (-1,)):
            left, right = (b, a) if owner == 1 else (a, b)
            m = MatchConfig(deck0=left[0], deck1=right[0], deck0_form_availability=left[1],
                            deck1_form_availability=right[1], seed=seed, king_tower_level=16,
                            minimum_card_level=16, level_cap=16)
            matches.append((m, owner))
    return matches


def validate_geometry(env, arena):
    ids = {cid: v for cid, v, _, _ in arena.specs}
    for cid in EVO:
        spec = env.card_specs[cid]
        if not spec.evolution or not np.array_equal(
                arena.masks[ids[cid]], batch_games.geometry(spec, env.ruleset_id, "evolution")):
            raise ValueError(f"觉醒牌 {cid} 需要独立的落点掩码")


def record(root, event, **fields):
    line = json.dumps(dict(event=event, time=time.time(), **fields), ensure_ascii=False, allow_nan=False)
    with (root/"events.jsonl").open("a") as f:
        print(line, file=f, flush=True)
    print(line, flush=True)


def save(root, name, row):
    tmp = root/(name+".tmp")
    with tmp.open("w") as f:
        json.dump(row, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(root/name)


def modules(state):
    model = train.Policy.from_weights(state["weights"]).eval()
    heads = rl.restore(state).eval()
    if not hasattr(heads, "forms"):
        heads.forms = skills.Forms()
    return model.cuda(), heads.cuda()


def stats(matches, games, cross):
    cast = 0
    evolved = Counter()
    for (m, owner), g in zip(matches, games, strict=True):
        if g["seed"] != m.seed or g["native"]["result_raw"] not in (-1, 0, 1) or (cross and owner != g["hog_owner"]):
            raise ValueError("对局终局、阵营或排程不完整")
        for o in ((owner,) if cross else (0, 1)):
            ids = m.deck1 if o else m.deck0
            n, a, b, _, _ = g["skills"][o]
            cast += n
            for idx, count in ((0, a), (2, b)):
                if count:
                    if ids[idx] not in EVO:
                        raise ValueError("非觉醒牌被计入")
                    evolved[ids[idx]] += count
    return cast, evolved


def runtime_record(root, signature):
    if not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError("训练运行身份摘要格式错误")
    path = root / "runtime-history" / f"{signature}.json"
    record = json.loads((path if path.exists() else root / "runtime.json").read_text())
    arena_runtime.verify_record(record, "fl16-offline", signature)
    return record


def remember_runtime(root, record):
    folder = root / "runtime-history"
    folder.mkdir(exist_ok=True)
    save(folder, f'{record["sha256"]}.json', record)


def run(root, rounds):
    if (root / "PAUSE").exists():
        record(root, "边界暂停")
        return
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if train.digest(PARENT) != SHA:
        raise ValueError("父模型摘要变化")
    source = torch.load(PARENT, map_location="cpu", weights_only=True)
    neural.require_learned(source)
    cards = source["cards"]
    last = root/"progress.json"
    step = 0
    state = source
    total = Counter()
    casts = 0
    if last.exists():
        prior = json.loads(last.read_text())
        step = prior["stages"]
        path = root/prior["checkpoint"]
        if train.digest(path) != prior["sha256"] or prior["parent"] != SHA or prior["rounds"] != rounds:
            raise ValueError("续训来源、目标或摘要不同")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["skill_step"] != step:
            raise ValueError("续训轮次变化")
        total.update({int(k): v for k, v in prior["evolved"].items()})
        casts = prior["casts"]
        previous_runtime = runtime_record(root, prior["runtime"])
        remember_runtime(root, previous_runtime)
        if step == 2 * rounds:
            return
    model, heads = modules(state)
    opt = torch.optim.AdamW([
        dict(params=model.parameters(), lr=rl.RECIPE["actor_lr"]),
        dict(params=[*heads.gate.parameters(), *heads.value.parameters()], lr=rl.RECIPE["critic_lr"]),
        dict(params=heads.tactics.parameters(), lr=neural.RECIPE["lr"]),
        dict(params=heads.forms.parameters(), lr=.001),
    ], weight_decay=0.)
    if step:
        opt.load_state_dict(state["optimizer"])
    record(root, "准备训练", completed=step*WIDTH, target=rounds*2*WIDTH, pid=os.getpid())
    with ExitStack() as stack:
        env, runtime = rl.environment(root/"arena", stack=stack)
        if not env.training_identity["backend"]["abi"] == "x86_64":
            raise ValueError("技能训练只允许 x86_64")
        if step and previous_runtime["live_reference"] != env.training_identity["live_reference"]:
            raise ValueError("续训参考引擎身份变化")
        round_games.preflight(env)
        arena = round_games.parallel_arena(root, env, runtime, cards)
        validate_geometry(env, arena)
        remember_runtime(root, env.training_identity)
        for k in range(step, 2*rounds):
            if (root/"PAUSE").exists():
                record(root, "边界暂停", stages=k)
                return
            if shutil.disk_usage(root).free < 5*2**30:
                raise OSError("空间不足，保留上次完整断点")
            stage_start = time.perf_counter()
            cross = bool(k % 2)
            stage = "交叉" if cross else "自博弈"
            matches = schedule(cards, k)
            participants = [(model, heads)]
            opponent = None
            if cross:
                # 首轮对手为初始网络。以后周期性更换为较早的冻结快照。
                frozen_step = 2*(k//4)
                if frozen_step:
                    fp = root/f"stage-{frozen_step:03}.pt"
                    if train.digest(fp) != json.loads(fp.with_suffix(".json").read_text())["sha256"]:
                        raise ValueError("冻结对手权重摘要错误")
                    opponent = train.digest(fp)
                    frozen = torch.load(fp, map_location="cpu", weights_only=True)
                else:
                    opponent, frozen = SHA, source
                torch.manual_seed(SEED)
                players = modules(frozen)
                for module in players:
                    module.requires_grad_(False)
                participants.insert(0, players)
            rng = np.random.default_rng([SEED, k, 1])
            torch.manual_seed(SEED + k + 1)
            actor = batch_games.BatchActor(WIDTH, participants)
            before = heads.forms.decision.weight.detach().clone()
            grid = heads.forms.place[-1].weight.detach().clone()
            record(root, "采集开始", stage=k+1, mode=stage, width=WIDTH, opponent=opponent)

            def update(arrays):
                return batch_games.ppo_update(model, heads, opt, rng, arrays, round_games.PARALLEL["lanes"])

            games, fit, cost = arena.play(actor, matches, update, rows="ppo")
            del actor
            env.check_reference()
            count, counts = stats(matches, games, cross)
            change = (heads.forms.decision.weight - before).detach().norm(dim=1)
            delta = dict(gate=change[0].item(), skill=change[1].item(),
                         place=(heads.forms.place[-1].weight-grid).detach().norm().item())
            if (not all(np.isfinite(x) and x > 0 for x in delta.values()) or fit["steps"] < 1
                    or len(games) != WIDTH or not count or not counts):
                raise ValueError("缺少技能、觉醒、有效梯度或完整对局")
            total.update(counts)
            casts += count
            result = dict(source, skill_parallel_arena=round_games.PARALLEL, skill_version=skills.VERSION, skill_step=k+1, skill_parent=SHA,
                          weights=model.state_dict(), rl_heads=heads.state_dict(), optimizer=opt.state_dict())
            result.pop("arena_only", None)
            if not all(torch.isfinite(v).all() for v in (*result["weights"].values(), *result["rl_heads"].values())):
                raise ValueError("模型权重非有限")
            path = root/f"stage-{k+1:03}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(result, tmp)
            tmp.replace(path)
            report = dict(parent=SHA, parallel_arena=round_games.PARALLEL, runtime=runtime, checkpoint=path.name, sha256=train.digest(path),
                          stages=k+1, completed=(k+1)*WIDTH, rounds=rounds, target=rounds*2*WIDTH,
                          casts=casts, evolved=dict(total), coverage=len(total), opponent=opponent,
                          mode=stage, timing=cost, update=fit, delta=delta, stage_casts=count,
                          stage_evolutions=dict(counts), unconfirmed=sum(r[3] for g in games for r in g["skills"]),
                          unrotated=sum(r[4] for g in games for r in g["skills"]))
            save(root, path.with_suffix(".json").name, dict(report, games=games))
            save(root, "progress.json", report)
            save(root, "runtime.json", env.training_identity)
            # 包含排程、建图、建局、学习、原始轨迹复读、环境复核和断点提交。
            elapsed = time.perf_counter() - stage_start
            record(root, "阶段完成", stage_seconds=elapsed, under_five_seconds=elapsed < 5., **report)
            progress_report(root)
        if len(total) != len(EVO):
            raise ValueError("仍有觉醒卡没有已执行记录")
        record(root, "训练配额完成", completed=rounds*2*WIDTH, coverage=len(total), casts=casts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("轮数应为正")
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.rounds)
