"""离线 PPO 断点与内存采集审计。该工具只验训练，不对实战回放下结论。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from native_runner.contracts import content_hash
from native_runner.crx_engine.re import ppo_selfplay as ppo
from native_runner.training.v4.offline_backend import _validated_identity
from native_runner.training.v4.offline_backend_fl16 import _encode, _identity, _match_payload, prepare_training_match
from native_runner.training.v4.policy_session import load_policy_v4, resolve_v4_checkpoint
from native_runner.training.v4.run_files import read_training_checkpoint, training_lock
from tools.ppo_fl16_common import digest

try:
    from orjson import loads
except ImportError:
    from json import loads


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(source, kind):
    line = source.readline(1024 * 1024 + 1024)
    require(line.endswith(b"\n"), f"内存记录不完整，预期 {kind}")
    row = loads(line)
    require(row["type"] == kind, f"记录顺序异常，预期 {kind}，实际 {row['type']}")
    return row


def _frame(row, evidence, tick):
    frame = row["frame"]
    raw = frame["ordinary"]
    gen = evidence["generation"]
    require(frame["ok"] is True and frame["atomic"] is True and raw["ok"] is True
            and frame["schema"] == "native-normal-tick-capture.v1" and raw["truncated"] is False
            and frame["generation"] == raw["generation"] == raw["stateEpoch"] == gen
            and frame["matchSha256"] == evidence["match_sha256"] and frame["rndSeed"] == evidence["seed"]
            and raw["tick"] == frame["tick"] == raw["steps"] == tick, f"原子帧或拍号不符，预期第 {tick} 拍")
    require(raw["count"] == raw["returned"] == len(raw["objects"]) > 0
            and all(o["slot"] == i for i, o in enumerate(raw["objects"]))
            and [p["owner"] for p in raw["players"]] == [0, 1]
            and all(p["accountId"] == o + 1 and p["elixir"] == p["elixirRaw"] / 10000
                    and p["crownsRaw"] == raw["crownsRaw"][o] and len(p["deck"]) == 8
                    for o, p in enumerate(raw["players"])), f"第 {tick} 拍原生玩家或实体缺失")
    end = tick == evidence["terminal_tick"]
    require(raw["finalized"] is raw["ended"] is end, f"第 {tick} 拍终局标志不符")
    if end:
        result = evidence["result_raw"]
        require(result in (-1, 0, 1) and result == raw["worldResultRaw"] == raw["worldResult"]
                and raw["winner"] == (None if result == -1 else result)
                and raw["crownsRaw"] == evidence["crowns"], "末拍原生结果或皇冠不符")
    else:
        require(raw["winner"] is None and raw["worldResult"] is None, "提前出现胜负结果")
    return raw


def _orders(records, before, after, executed, rejected):
    """独立按原始手牌核实队列命令，另计轮转同窗内确实发生扣水的次数。"""
    counts = [0, 0]
    charged = abilities = 0
    for order in records:
        receipt = order["receipt"]
        slot, cid, x, y, ability, _, _ = order["fields"]
        owner = receipt["owner"]
        require(owner in (0, 1) and receipt["ok"] is True and receipt["async"] is True
                and receipt["generation"] == before["generation"] and receipt["queuedTick"] == before["tick"]
                and before["tick"] < receipt["executeTick"] <= before["tick"] + 40, "命令回执与发令帧不符")
        counts[owner] += 1
        if ability == 1:
            require(slot == -1 and cid == 0, "技能请求中出现手牌")
            abilities += 1
            continue
        p, q = before["players"][owner], after["players"][owner]
        hand = [c for c in p["hand"] if c["handIndex"] == slot]
        require(ability == 0 and 0 <= x < 18000 and 0 <= y < 32000 and len(hand) == 1
                and cid == receipt["cardId"] and all(hand[0][key] == receipt[key] for key in (
                    "cardId", "cardParameter", "commandCardId", "deckSlot", "cost"
                )) and receipt["formCode"] == receipt["cardParameter"] & 15, "命令与原生手牌或坐标不符")
        require(receipt["executeTick"] == before["tick"] + 1, "普通出牌未按下一拍执行")
        if any(c["handIndex"] == slot and c["deckSlot"] == receipt["deckSlot"]
               and c["cardId"] == cid and c["cardParameter"] == receipt["cardParameter"] for c in q["hand"]):
            rejected[owner] += 1
        else:
            executed[owner] += 1
            charged += int(q["elixirRaw"] < p["elixirRaw"])
    return counts, charged, abilities


def verify_trace(path, record, runtime, *, expected_match=None, warmup=130, step=5):
    evidence = record["evidence"]
    require(digest(path) == evidence["trace_sha256"], f"原始压缩记录摘要不符 {path}")
    require(evidence["seed"] == record["seed"] and evidence["terminal_tick"] > warmup, "种子或终局范围不符")
    end = evidence["terminal_tick"]
    with gzip.open(path, "rb") as source:
        header = _read(source, "configure")
        identity = header["identity"]
        actual = _identity(identity, runtime["client_sha256"], runtime["probe_sha256"])
        require(identity == actual and _validated_identity(actual) == runtime, "内存记录与训练后端指纹不一致")
        config = header["match"]
        require((expected_match is None or expected_match == config) and config["cmd"] == config["evt"] == []
                and config["rndSeed"] == record["seed"] and header["generation"] == evidence["generation"]
                and header["match_sha256"] == evidence["match_sha256"]
                == hashlib.sha256(_encode(config).encode()).hexdigest(), "建局输入、种子或配方不一致")
        first = _frame(_read(source, "state"), evidence, 0)
        require(first["queuedCommands"] == 0 and first["crownsRaw"] == [0, 0], "开局有残留命令或皇冠")
        for o, player in enumerate(first["players"]):
            expected = config["battle"][f"deck{o}"]["sp"]
            require([(c["deckSlot"], c["cardId"], c["levelIndex"]) for c in player["deck"]]
                    == [(i, c["d"], c["l"]) for i, c in enumerate(expected)], "实读初始牌序或等级与请求不符")
        before = _frame(_read(source, "state"), evidence, warmup)
        rewards = [[], []]
        executed = [0, 0]
        rejected = [0, 0]
        decisions = charged = abilities = 0
        while before["tick"] < end:
            orders = []
            while True:
                line = source.readline(1024 * 1024 + 1024)
                require(line.endswith(b"\n"), "缺失下一决策拍的内存记录")
                row = loads(line)
                if row["type"] == "state":
                    break
                require(row["type"] == "action", "命令与拍号记录次序有误")
                orders.append(row)
            after = _frame(row, evidence, min(before["tick"] + step, end))
            counts, spent, skills = _orders(orders, before, after, executed, rejected)
            charged += spent
            abilities += skills
            decision = _read(source, "decision")
            require(decision["tick"] == before["tick"] and decision["next_tick"] == after["tick"]
                    and decision["executed"] == executed and decision["rejected"] == rejected,
                    f"第 {before['tick']} 拍轮转核验与决策记录不符")
            require(len(decision["actions"]) == 2 and all(
                len(decision[key]) == 2 and all(math.isfinite(x) for x in decision[key])
                for key in ("rewards", "values", "log_probs")), "双侧决策分数或奖励无效")
            require(abs(sum(decision["rewards"])) <= 1e-6, "奖励非零和")
            for o, action in enumerate(decision["actions"]):
                require(action["gate"] == int(counts[o] > 0) and action["micro_action_count"] == counts[o],
                        "采样动作数量与原生回执不一致")
                rewards[o].append(decision["rewards"][o])
            decisions += 1
            before = after
        require(_read(source, "state") == row, "两次原生终局内存记录冲突")
        status = _read(source, "verified")["status"]
        require(status["ok"] is True and status["finalized"] is True and status["tick"] == end
                and status["generation"] == evidence["generation"]
                and status["matchSha256"] == evidence["match_sha256"]
                and status["worldResultRaw"] == evidence["result_raw"] and not source.read(1), "独立终局核验失败")
    require(all(executed) and executed == evidence["executed"] and rejected == evidence["rejected"]
            and record["steps"] == [decisions, decisions] and record["winner"] == before["winner"]
            and record["reward_sums"] == list(map(sum, rewards)), "轨迹、执行数、奖励或原生胜负与轮次日志不符")
    return {"valid_frames": decisions * 2, "executed": sum(executed), "rejected": sum(rejected),
            "elixir_drops": charged, "ability_requests": abilities}


def _finite_parameters(payload, optimizer_steps):
    weights = payload["model_state_dict"]
    states = payload["optimizer_state_dict"]["state"]
    require(states and max(int(v["step"]) for v in states.values()) == optimizer_steps,
            "AdamW 累计步数与已提交更新不一致")
    for name, tensor in weights.items():
        require(bool(tensor.isfinite().all()), f"模型含非有限参数 {name}")
    for state in states.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                require(bool(value.isfinite().all()), "优化器包含非有限状态")


def _changes(base, current):
    changes = {}
    for name in ("gate_head", "candidate_query", "location_query", "value_head"):
        delta = [(tensor - base[key]).float().square().sum() for key, tensor in current.items()
                 if key.startswith(name + ".")]
        change = float(torch.stack(delta).sum().sqrt()) if delta else 0.0
        require(math.isfinite(change) and change > 0, f"{name} 与初始权重没有有效差异")
        changes[name] = change
    return changes


def _read_log(out):
    matches, rollouts, updates = {}, {}, {}
    starts = []
    with (out / "ppo_metrics.jsonl").open("rb") as handle:
        for line in handle:
            row = loads(line)
            event = row["event"]
            if event == "start":
                starts.append(row)
            elif event == "match_done":
                key = row["evidence"]["trace_sha256"]
                require(key not in matches, "重复使用了同一局的内存记录")
                matches[key] = row
            elif event == "rollout":
                rollouts[row["policy_state_id"]] = row
            elif event == "update_done":
                require(row["update"] not in updates, "日志中重复提交了同一轮")
                updates[row["update"]] = row
    require(starts and not starts[0]["resume"] and starts[0]["update"] == 0, "缺失新训起点")
    return matches, rollouts, updates, starts


def _audit(out):
    matches, rollouts, updates, starts = _read_log(out)
    latest = ppo._checkpoint_source(out, None, True)
    count = int(latest.stem.removeprefix("ppo-step-"))
    require(sorted(updates) == list(range(1, count + 1)), "训练日志和已提交轮次不连续")
    recipe, runtime = starts[0]["recipe"], starts[0]["runtime"]
    recipe_sha = content_hash(recipe)
    require(recipe["schema"] == "offline-ppo-selfplay.v1" and _validated_identity(runtime) == runtime
            and recipe["deck_pool_sha256"] == digest(ppo.DECK_POOL_PATH), "训练配方、后端身份或卡组池不一致")
    pool = ppo._load_deck_pool()
    hog = ppo._hog_entry(pool)
    base_path = resolve_v4_checkpoint(starts[0]["checkpoint"])
    parent_sha = digest(base_path)
    require(parent_sha == recipe["base_checkpoint_sha256"], "初始自训权重摘要不符")
    for start in starts:
        prev = start["update"]
        require(start["runtime"] == runtime and start["recipe_sha256"] == recipe_sha
                and start["recipe"] == recipe and start["runtime_sha256"] == runtime["sha256"]
                and start["checkpoint_sha256"] == (updates[prev]["checkpoint_sha256"] if prev else parent_sha)
                and (not prev or start["checkpoint_id"] == updates[prev]["checkpoint_id"]), "续训起点、配方或环境变化")
    total = dict(matches=0, valid_frames=0, executed=0, rejected=0, elixir_drops=0,
                 ability_requests=0, optimizer_steps=0, scored_frames=0)
    winners = [0, 0, 0]
    lengths, seen, summaries = [], set(), []
    for step in range(1, count + 1):
        checkpoint = out / f"ppo-step-{step:08d}.pt"
        payload = read_training_checkpoint(checkpoint, stage="ppo-selfplay", step=step)
        extra = payload["extra"]
        record = updates[step]
        checksum = digest(checkpoint)
        state_id = extra["policy_state_id"]
        rollout = rollouts[state_id]
        require(record["checkpoint_sha256"] == checksum and record["checkpoint_id"] == payload["checkpoint_id"]
                and extra["parent_sha256"] == parent_sha and record["policy_state_id"] == state_id
                and record["recipe_sha256"] == recipe_sha == extra["recipe_sha256"]
                and extra["recipe"] == recipe and extra["runtime"] == runtime
                and extra["runtime_sha256"] == runtime["sha256"] and rollout["update"] == step - 1,
                f"第 {step} 轮断点、父权重或环境不匹配")
        require(all(payload["ppo_" + key] == value for key, value in recipe["sampling"].items())
                and payload["gamma_per_decision"] == recipe["ppo"]["gamma"]
                and payload["gae_lambda"] == recipe["ppo"]["gae_lambda"], "采样温度、折扣或 GAE 参数不一致")
        batch = extra["match_records"]
        require(len(batch) == recipe["matches_per_update"] == extra["matches"]
                and rollout["lanes"] == len(batch) * 2, f"第 {step} 轮采集不完整")
        rng = random.Random(f"{recipe['seed']}:{step - 1}")
        frames = 0
        for index, match in enumerate(batch, 1):
            evidence = match["evidence"]
            trace_hash = evidence["trace_sha256"]
            event = matches[trace_hash]
            require(trace_hash not in seen and event["update"] == step - 1 and index == match["match"]
                    and all(event.get(k) == v for k, v in match.items()), f"第 {step} 轮对局记录重复或不符")
            seen.add(trace_hash)
            selected = ppo._match_config(rng, hog, pool, recipe["pool_frac"])
            expected = _match_payload(prepare_training_match(selected))
            path = out / "traces" / Path(evidence["trace"]).name
            result = verify_trace(path, match, runtime, expected_match=expected,
                                  warmup=recipe["environment"]["warmup_ticks"], step=recipe["decision_ticks"])
            frames += result["valid_frames"]
            for key, value in result.items():
                total[key] += value
            total["matches"] += 1
            lengths.append(evidence["terminal_tick"])
            winners[match["winner"] if match["winner"] is not None else 2] += 1
        require(frames == extra["valid_frames"] == rollout["valid_frames"]
                and max(max(r["steps"]) for r in batch) == rollout["horizon"] == extra["horizon"],
                f"第 {step} 轮有效决策数或补齐长度有误")
        metrics = extra["optimization"]
        scored = sum(int(row["valid_count"]) for row in metrics)
        require(len(metrics) == record["optimizer_steps"] == extra["optimizer_steps"] > 0
                and metrics == record["optimization"] and scored == record["scored_frames"]
                and all(all(math.isfinite(x) for x in row.values()) and row["valid_count"] > 0 for row in metrics)
                and any(row["gradient_norm"] > 0 for row in metrics), "优化日志不完整或梯度异常")
        target = recipe["ppo"]["target_kl"]
        early = target is not None and metrics[-1]["approx_kl"] > target
        require(scored == frames * recipe["epochs"] or (early and 0 < scored <= frames * recipe["epochs"]),
                f"第 {step} 轮实际参与损失计算的决策数不符")
        total["optimizer_steps"] += len(metrics)
        total["scored_frames"] += scored
        _finite_parameters(payload, total["optimizer_steps"])
        summaries.append({"step": step, "valid_frames": frames, "optimizer_steps": len(metrics),
                          "max_approx_kl": max(row["approx_kl"] for row in metrics),
                          "max_clip_fraction": max(row["clip_fraction"] for row in metrics),
                          "last_gradient_norm": metrics[-1]["gradient_norm"],
                          "checkpoint_sha256": checksum})
        parent_sha = checksum
    base = load_policy_v4(base_path, device="cpu", weights_only=True)
    last = load_policy_v4(latest, device="cpu", expected_sha256=parent_sha, weights_only=True)
    require(last.update_step == count and last.checkpoint_id == updates[count]["checkpoint_id"]
            and base.checkpoint_id == starts[0]["checkpoint_id"], "模型复载后断点身份不同")
    return dict(schema="fl16-ppo-audit.v1", verified=True, updates=count, **total, resumes=len(starts) - 1,
                terminal_tick_range=[min(lengths), max(lengths)], wins_by_owner=winners[:2], draws=winners[2],
                checkpoint=str(latest), checkpoint_id=last.checkpoint_id, checkpoint_sha256=parent_sha,
                base_checkpoint=str(base_path), base_checkpoint_sha256=base.checkpoint_sha256,
                head_l2_change=_changes(base.model.state_dict(), last.model.state_dict()),
                runtime=runtime, recipe_sha256=recipe_sha, rounds=summaries)


def verify_run(directory):
    out = Path(directory).expanduser().resolve(strict=True)
    with training_lock(out):
        report = _audit(out)
        path = out / "ppo_audit.json"
        tmp = out / f".ppo-audit-{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="独立离线 PPO 训练目录")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    print(json.dumps(verify_run(args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
