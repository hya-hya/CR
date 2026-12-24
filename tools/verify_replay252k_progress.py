"""只读复核单轮独立训练已提交的断点和原生轨迹。未完成轮次不得作为选轮结果。"""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import zstandard

from native_runner.match_factory import NATIVE_GAMEPLAY_END_TICK, MatchConfig
from native_runner.training.replay252k import arena_runtime, boundary, duel, ladder, round_games, spells, train, volume
from native_runner.training.v4.offline_backend import _validated_identity
from native_runner.training.v4.offline_backend_fl16 import _encode, _identity, _match_payload, prepare_training_match
from tools.verify_ppo_fl16 import _frame, _orders, _read, loads, require


def audit_game(out, game, backend, match, *, decision_ticks=1):
    require(decision_ticks in (1, 5, 10, 15, 20, 25, 30, 40) and game.get("decision_ticks", 5) == decision_ticks,
            "原生决策间隔与训练配方不一致")
    if decision_ticks == 1:
        round_games.verify_cadence(game, round_games.PARALLEL)
    arena_runtime.verify_trace(out, game)
    evidence = game["native"]
    path = out.with_name(out.name + ".arena") / "traces" / evidence["trace"]
    data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    require(hashlib.sha256(data).hexdigest() == evidence["jsonl_sha256"], "原始内存记录摘要不符")
    source = io.BytesIO(data)
    header = _read(source, "configure")
    if backend.get("abi") == "x86_64":
        from native_runner.training.replay252k.x86_arena import SERVICE
        require(backend.get("service") == SERVICE, "x86 离线场地身份无效")
        ident = header["identity"]  # 已固定的 x86 本机进程直接提供完整识别字段。
    else:
        ident = _identity(header["identity"], backend["client_sha256"], backend["probe_sha256"])
    require(_validated_identity(ident) == backend, "训练桥身份变更")
    expected = _match_payload(prepare_training_match(match))
    require(
        header["match"] == expected
        and header["seed"] == game["seed"] == match.seed
        and header["generation"] == evidence["generation"]
        and header["match_sha256"]
        == evidence["match_sha256"]
        == hashlib.sha256(_encode(expected).encode()).hexdigest(),
        "轨迹与排程不一致",
    )
    first = _frame(_read(source, "state"), evidence, 0)
    require(first["queuedCommands"] == 0 and first["crownsRaw"] == [0, 0], "开局有残留状态")
    for owner, player in enumerate(first["players"]):
        rows = expected["battle"][f"deck{owner}"]["sp"]
        require(
            [(c["deckSlot"], c["cardId"], c["levelIndex"]) for c in player["deck"]]
            == [(i, c["d"], c["l"]) for i, c in enumerate(rows)],
            "开局牌序或等级异常",
        )
    before = _frame(_read(source, "state"), evidence, 130)
    executed, rejected = [0, 0], [0, 0]
    charged = 0
    while before["tick"] < game["ticks"]:
        orders = []
        while True:
            row = loads(source.readline())
            if row["type"] == "state":
                break
            require(row["type"] == "action", "缺失决策帧或命令次序异常")
            require(before["tick"] < NATIVE_GAMEPLAY_END_TICK, "加时结算期间仍在发出部署命令")
            orders.append(row)
        after = _frame(row, evidence, min(game["ticks"], before["tick"] + decision_ticks))
        _, drops, abilities = _orders(orders, before, after, executed, rejected)
        require(not abilities, "普通出牌训练出现技能")
        charged += drops
        before = after
    require(_frame(_read(source, "state"), evidence, game["ticks"]) == before, "重复读取末拍不一致")
    status = _read(source, "verified")["status"]
    require(
        not source.read()
        and status["finalized"] is True
        and status["tick"] == game["ticks"]
        and status["generation"] == evidence["generation"]
        and status["matchSha256"] == evidence["match_sha256"]
        and status["worldResultRaw"] == evidence["result_raw"],
        "终局证据不符",
    )
    require(
        game["result"] == {-1: [0, 0], 0: [1, -1], 1: [-1, 1]}[evidence["result_raw"]]
        and sum(executed) == game["executed"]
        and min(executed) > 0
        and sum(rejected) == 0
        and game.get("plays", executed) == executed,
        "执行记录或双方奖赏不符",
    )
    return sum(executed), sum(rejected), charged


def audit(out):
    raw = (out / "arena-progress.pt").read_bytes()
    require(hashlib.sha256(raw[32:]).digest() == raw[:32], "断点摘要不符")
    state = torch.load(io.BytesIO(raw[32:]), weights_only=True, map_location="cpu")
    key = state["key"]
    runtime = json.loads((out / "arena-runtime.json").read_text())
    arena_runtime.verify_record(runtime, "fl16-offline", key["runtime"])
    identity = key["identity"]
    info = json.loads((out / "pending-arena.json").read_text())
    require(
        identity == info["identity"]
        and key["pending"] == info["sha256"] == boundary.fingerprint(out / "pending-arena.pt"),
        "前置断点不符",
    )
    for name, sha in identity["partitions"].items():
        require(boundary.fingerprint(out / (name + ".txt")) == sha, "数据分区发生变化")
    replay_games = identity["target"]
    if identity["version"] >= 3:
        require("arena_games" in identity, "断点缺少博弈配额")
    if identity["version"] >= 4:
        tags = (out / "hog26_train.txt").read_text().splitlines()
        counts = info["counts"]
        require(0 < len(set(tags)) == len(tags) == identity["hog26_games"] == counts["games"] == counts["unique"]
                and set(tags).issubset((out / "train.txt").read_text().splitlines()), "速猪专精配额与训练分区不符")
    target = volume.arena_target(identity, replay_games)
    require(info["counts"]["tasks"] == dict.fromkeys(volume.TASKS, replay_games), "回放监督场数不足")
    pending = json.loads((out / "pending-dev.json").read_text())
    train.validate_mask_record(pending)
    train.validate_opponent_record(pending)
    spells.validate_record(pending)
    boundary.validate_pending(out, identity, pending, info["counts"])
    if identity["version"] >= 5:
        from native_runner.training.replay252k import reinforcement as rl

        replay = torch.load(out / "pending-arena.pt", weights_only=True, map_location="cpu")
        require(replay["identity"] == identity and replay["counts"] == info["counts"], "离线阶段权重与记录不符")
        rl.offline_critic(dict(replay_recipe=identity["replay_recipe"], offline_critic=replay["offline_critic"]))
        # 断点身份经过 JSON 序列化，先完整匹配配方，再恢复其中的元组。
        recipe = next((item for item in train.RECIPES
                       if json.loads(json.dumps(item)) == identity["opponent_recipe"]), None)
        require(recipe is not None, "对手监督配方不一致")
        train.opponent_tasks(identity["cards"], dict(opponent_recipe=recipe, opponent=replay["opponent"]))
    seed = int(identity["options"]["seed"])
    seeds = np.random.default_rng(seed + 2**33).choice(2**31 - 1, size=target, replace=False)
    decks = duel.pool(identity["cards"])
    fixtures = round_games.fixtures(decks, target, np.random.default_rng(seed + 2**34), 1)
    scheduled = ((deck, int(number) + 1, owner) for deck, number, owners in fixtures for owner in owners)
    stages = {}
    top = "ladder" in identity
    if top:
        require(identity["ladder"] in (ladder.RECIPE, ladder.MIRROR, ladder.LEGACY_RECIPE, ladder.LEGACY_MIRROR, ladder.DECK_CROSS) and target in (volume.LEGACY_ARENA_GAMES, volume.ARENA_GAMES), "天梯训练配方不符")
    for mode in ("ppo", "duel"):
        name = mode + "-1.jsonl.gz"
        if name not in state["stages"]:
            continue
        stage = state["stages"][name]
        report = stage["report"]
        require(report["file"] == name and 0 < report["count"] <= target, "阶段计数无效")
        if mode == "duel":
            require(stages["ppo"]["games"] == target, "自博弈未完成就开始交叉博弈")
        count = played = rejected = charged = 0
        if top:
            scheduled = iter(ladder.schedule(identity["cards"], seed, mode == "duel", 1,
                                               target=target, mirror=ladder.mirror_stage(identity["ladder"], mode == "duel")))
        sha = hashlib.sha256()
        with (out / name).open("rb") as f:
            prefix = f.read(stage["length"])
        require(len(prefix) == stage["length"], "缺少已提交日志")
        with gzip.GzipFile(fileobj=io.BytesIO(prefix)) as stream:
            for line in stream:
                sha.update(line)
                game = loads(line)
                if mode == "ppo" and not top:
                    a = b = duel.HOG
                    number = int(seeds[count]) + 1
                else:
                    deck, number, owner = next(scheduled)
                    require(owner == game["hog_owner"] and tuple(game["deck"]) == deck, "换边卡组不符")
                    a, b = (deck, duel.HOG) if owner else (duel.HOG, deck)
                match = MatchConfig(deck0=a, deck1=b, seed=number, location=15000000)
                done, bad, drops = audit_game(out, game, runtime["backend"], match, decision_ticks=key.get("decision_ticks", 5))
                played += done
                rejected += bad
                charged += drops
                count += 1
        require(count == report["count"] and sha.hexdigest() == report["sha256"], "逐局日志不完整")
        stages[mode] = {
            "games": count,
            "executed": played,
            "rejected": rejected,
            "elixir_drops": charged,
            "optimizer_steps": stage["counters"]["steps"],
        }
    for name in ("model", "heads"):
        require(all(torch.isfinite(v).all() for v in state["modules"][name].values()), "模型参数异常")
    return {
        "scope": "committed_prefix",
        "runtime": key["runtime"],
        "replay_games": replay_games,
        "target_per_stage": target,
        "offline": info["counts"],
        "pending_mobile_joint": train.mobile_joint(pending["dev"]),
        "stages": stages,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(audit(parser.parse_args().out), ensure_ascii=False, indent=2, allow_nan=False))
