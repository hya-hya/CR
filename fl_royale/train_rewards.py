"""FL Royale 师生胜负与塔血奖励。每次调用只运行一轮，保留已中断的采集现场。"""

import argparse
import fcntl
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .hog26_deck import FIRST, LIMIT, STRIDE, TEACHER_FIRST
from .models import ROOT, digest, local_catalog
from .phone_timing import validate as validate_phone_timing
from .reward_audit import parity_summary, summarize, verify_audit, verify_placements, verify_windows
from .reward_baseline import fit
from .reward_match import SCHEDULE, score_summary
from .rewards import (
    EXPANDED_PARAMETERS, EXPANDED_RECIPE, LEGACY_EXPANDED_RECIPE, PARAMETERS, PREVIOUS_EXPANDED_RECIPE,
    RECIPE, SHAPING, STEP, tower_deltas,
)
from .on_device.python.spell_placement import SUPERVISION_WEIGHT
from .training import ARCHITECTURE, FIRST_FRAME, MIN_EXECUTION_TICKS, REWARD, WIDTH, training_plan, verify

REPO = ROOT.parent
SOURCES = (
    "fl_royale/train_rewards.py",
    "fl_royale/training.py",
    "fl_royale/models.py",
    "native_runner/training/replay252k/export.py",
    "native_runner/training/replay252k/reinforcement.py",
    "native_runner/training/replay252k/x86_arena.py",
    "native_runner/training/replay252k/arena_runtime.py",
    "fl_royale/rewards.py",
    "fl_royale/reward_match.py",
    "fl_royale/phone_timing.py",
    "fl_royale/on_device/python/mobile_fair.py",
    "fl_royale/duel_policy.py",
    "native_runner/match_factory.py",
    "native_runner/data/native_match.json",
    "fl_royale/reward_baseline.py",
    "fl_royale/reward_worker.py",
    "fl_royale/reward_audit.py",
    "fl_royale/reward_host.py",
    "fl_royale/reward_host.cpp",
    "native_runner/training/cpp_loader.py",
    "fl_royale/student_batch.py",
    "fl_royale/on_device/python/skill_policy.py",
    "fl_royale/on_device/python/spell_placement.py",
    "fl_royale/on_device/python/opponent_tracking.py",
    "fl_royale/tools/local_collection.py",
    "native_runner/timeline.py",
    "fl_royale/hog26_deck.py",
    "native_runner/training/replay252k/neural.py",
    "native_runner/training/replay252k/skills.py",
    "native_runner/training/replay252k/batch_actor.py",
    "native_runner/training/replay252k/batch_attention.py",
    "native_runner/training/replay252k/model.py",
    "native_runner/training/replay252k/training_core.cpp",
    "fl_royale/on_device/python/replay_policy.py",
    "fl_royale/on_device/python/local_v16.py",
    "native_runner/battle_env.py",
    "native_runner/arena.py",
    "native_runner/card_specs.py",
    "native_runner/contracts.py",
    "native_runner/rich_telemetry_adapter.py",
    "native_runner/rich_synth.py",
    "native_runner/training/v4/parallel_fl16.py",
    "native_runner/training/v4/offline_backend_fl16.py",
    "native_runner/training/v4/frozen_teacher.py",
    "native_runner/training/v4/components.py",
    "native_runner/training/v4/config.py",
    "native_runner/training/v4/expert.py",
    "native_runner/training/v4/ppo_runtime.py",
    "native_runner/training/v4/model.py",
    "native_runner/training/v4/decoding.py",
    "native_runner/training/v4/tensorizer.py",
    "native_runner/training/v4/tensors.py",
    "native_runner/training/v4/offline_backend.py",
    "native_runner/training/replay252k/x86_64/Arena.java",
    "native_runner/training/replay252k/x86_64/arena.cpp",
    "native_runner/training/replay252k/x86_64/full_request.h",
    "fl_royale/baseline/native_runner/probe/cr_probe_v16.cpp",
    "fl_royale/baseline/native_runner/probe/battle_actions_v16.h",
    "fl_royale/baseline/native_runner/probe/battle_frame_v16.h",
    "fl_royale/baseline/native_runner/probe/ppo_batch_v16.h",
    "fl_royale/baseline/native_runner/probe/ppo_ability_v16.h",
    "fl_royale/baseline/native_runner/probe/ppo_packets_v16.h",
    "fl_royale/baseline/native_runner/probe/probe_sha256.h",
    "fl_royale/baseline/native_runner/probe/ppo_protocol_v16.h",
    "fl_royale/baseline/native_runner/probe/ppo_world_v16.h",
    "fl_royale/baseline/native_runner/probe/battle_memory_v16.h",
    "fl_royale/baseline/native_runner/probe/probe_json.h",
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data, *, compact=False):
    tmp = path.with_suffix(".stage")
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, **options) + "\n", encoding="utf-8")
    tmp.replace(path)


def sources():
    return {name: digest(REPO / name) for name in SOURCES}


def training_inputs(parent, teacher, *, expanded=False, phone_timing=None):
    """启动记录、采集和验收使用同一份配方与传输约定。"""
    return {
        "architecture": ARCHITECTURE,
        "parent": parent,
        "teacher": teacher,
        "worlds": WIDTH,
        "transport": "batch_request_into",
        "teacher_transport": "shared_columns_v1",
        "recipe": EXPANDED_RECIPE if expanded else RECIPE,
        "shaping": SHAPING,
        "update_step": STEP,
        "decision_stride": STRIDE,
        "first_frame": FIRST_FRAME,
        "policy_observations": "mobile_fair_five_tick_own_receipts",
        "phone_timing": phone_timing,
        "minimum_execution_ticks": MIN_EXECUTION_TICKS,
        "student_first": FIRST,
        "teacher_first": TEACHER_FIRST,
        "decision_limit": LIMIT,
        "teacher_sampling": "act_with_uniforms_java_random_v1",
        "opponent_schedule": list(SCHEDULE),
        "student_device": "cuda",
        "student_transport": "public_rotation_v3",
        "spell_placement_supervision": SUPERVISION_WEIGHT,
    }


def stopped(root):
    return [name for name in ("STOP-TRAINING", "PAUSE") if (root / name).exists()]


def next_output(root, number):
    # 未完成的目录与接口摘要都保留，重试从上一轮已复核的权重重新建立全部世界。
    out = root / f"round-{number:04d}"
    attempt = 1
    while out.exists() or out.with_suffix(".interface.json").exists():
        attempt += 1
        out = root / f"round-{number:04d}-attempt-{attempt:02d}"
    return out


def parent_checkpoint(root, rounds, student):
    if not rounds:
        return student.checkpoint
    last = rounds[-1]
    parent = Path(last["candidate"]).resolve()
    folder = parent.parent.parent
    if (
        folder.parent != root
        or parent != folder / "batch-1024/candidate.pt"
        or last["round"] != len(rounds)
        or last["games"] != WIDTH
    ):
        raise ValueError("上一轮目录或采集配额不符")
    clock = folder / "wall-clock.json"
    if clock.exists():
        record = read(clock)
        if not record["completed"] or record["audit"]["terminal"] != WIDTH or record["audit"]["capped"]:
            raise ValueError("上一轮没有完整终局")
    else:
        record = read(folder / "recovered.json")
        if (
            last["updated"]
            or record["matches_verified"] != WIDTH
            or last["scored_sha"] != record["audit"]["checkpoint_sha"]
        ):
            raise ValueError("恢复记录没有证明整批未更新")
    if digest(parent) != record["audit"]["checkpoint_sha"]:
        raise ValueError("上一轮候选权重与摘要不符")
    return parent


def new_seed(directory):
    history = []
    for path in directory.rglob("inputs.json"):
        try:
            spec = read(path)
            seed, size = spec.get("seed"), spec.get("worlds")
            if type(seed) is int and type(size) is int and size > 0:
                history.append((range(seed, seed + size * 7919, 7919), range(seed, seed + size)))
        except (OSError, ValueError):
            continue
    while True:
        seed = 1_000_000_000 + secrets.randbelow(1_000_000_000)
        worlds = range(seed, seed + WIDTH * 7919, 7919)
        if not any(any(s in spaced or s in contiguous for s in worlds) for spaced, contiguous in history):
            return seed


def verified_games(out, plan, timing, *, evaluation=False, phone_timing=None):
    """更新前和登记轮次前分别从磁盘复核，两个阶段执行同一套证据检查。"""
    rows = [read(out / "reward-games" / f"{i:04d}.json") for i in range(WIDTH)]
    scores = verify(rows, plan, evaluation=evaluation, phone_timing=phone_timing)
    verify_windows(rows, timing, phone_timing=phone_timing)
    for world, row in enumerate(rows):
        try:
            if type(row.get("initial_tick")) is not int or row["initial_tick"] != 0:
                raise ValueError("缺少对手账本起点的零拍记录")
            verify_audit(row)
            verify_placements(row)
            if row["shaping"] != tower_deltas(row)[2]:
                raise ValueError("逐局塔血奖励与原始塔血不一致")
        except ValueError as exc:
            raise ValueError(f"世界 {world}、种子 {row['seed']}、终局拍 {row['terminal_tick']}：{exc}") from exc
    return rows, scores


def result(out, number, seed, parent, teacher, *, expanded=False, phone_timing=None):
    clock = read(out / "wall-clock.json")
    audit = clock["audit"]
    batch = out / "batch-1024"
    report = read(batch / "report.json")
    inputs = dict(training_inputs(digest(parent), teacher.sha256, expanded=expanded, phone_timing=phone_timing), seed=seed)
    parameters = EXPANDED_PARAMETERS if expanded else PARAMETERS
    if read(out / "inputs.json") != inputs or any(report.get(k) != v for k, v in inputs.items()):
        raise ValueError("采集输入与训练配方或接口不一致")
    candidate = batch / "candidate.pt"
    timing = report["timing"]
    rows, scores = verified_games(out, training_plan(seed), timing, phone_timing=phone_timing)
    breakdown = score_summary(rows)
    wins, draws, losses = (scores[key] for key in ("win", "draw", "loss"))
    from native_runner.training.v4.parallel_fl16 import REWARD_TRAINING

    _, baseline = fit(rows, REWARD_TRAINING.span)
    if any(timing[k] != v for k, v in parity_summary(rows).items()):
        raise ValueError("GPU 同批比对摘要不符")
    updated = report["updated"]
    changed = report["updated_parameters"]
    step = STEP * min(1.0, report["gradient_norm"])
    if not (
        report["schema"] == inputs["recipe"]
        and report["reward"] == REWARD
        and report["interface"] == summarize(rows)
        and report["by_opponent"] == breakdown
        and report["decisions"] == sum(r["decisions"] for r in rows)
        and report["baseline"] == baseline
        and report["baseline"]["windows"] == timing["student_windows"]
        and report["trained_decisions"] == sum(r["trained_decisions"] for r in rows)
        and report["placement_decisions"] == sum(r["placement_decisions"] for r in rows)
        and all(
            math.isfinite(report[k]) and report[k] >= 0
            for k in (
                "gradient_norm",
                "shaping_norm",
                "terminal_norm",
                "decision_norm",
                "placement_norm",
                "proposed_l2",
                "applied_l2",
                "rounding_l2",
            )
        )
        and updated is (report["gradient_norm"] > 0)
        and updated == (report["applied_l2"] > 0)
        and math.isclose(
            math.hypot(report["decision_norm"], report["placement_norm"]), report["gradient_norm"], rel_tol=1e-10
        )
        and math.isclose(report["proposed_l2"], step, rel_tol=2e-6)
        and math.isclose(report["applied_l2"], report["proposed_l2"], abs_tol=report["rounding_l2"], rel_tol=1e-12)
        and report["rounding_l2"] <= report["proposed_l2"]
        and updated == bool(changed)
        and changed == [k for k in parameters if k in changed]
        and (report["decision_norm"] > 0 or not any(k.startswith("forms.decision") for k in changed))
        and (report["placement_norm"] > 0 or not any(k.startswith("forms.place") for k in changed))
        and updated == (audit["checkpoint_sha"] != report["parent"])
        and (
            max(wins, draws, losses) < WIDTH
            or (report["terminal_norm"] == 0 and report["shaping_norm"] == report["gradient_norm"])
        )
        and clock["completed"]
        and audit["games"] == audit["terminal"] == WIDTH
        and not audit["capped"]
        and audit["runtime"]["backend"]["offline_only"] is True
        and audit["runtime"]["backend"]["abi"] == "x86_64"
        and audit["runtime"]["backend"]["service"] == "fl16-local-batch"
        and report["training_games"] == WIDTH
        and (wins, draws, losses) == (report["wins"], report["draws"], report["losses"])
        and teacher.sha256 == digest(teacher.checkpoint)
        and audit["checkpoint_sha"] == digest(candidate)
        and audit["mobile_sha"] == digest(batch / "candidate-mobile.npz")
    ):
        raise ValueError("训练摘要与逐局记录或权重不一致")
    return {
        "round": number,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "games": WIDTH,
        "win_rate": wins / WIDTH,
        "score_scope": "training_parent_against_teacher",
        "phone_timing_log_sha256": phone_timing["log_sha256"] if phone_timing is not None else None,
        "by_opponent": breakdown,
        "passed": wins / WIDTH >= 0.60 and breakdown["hog26"]["by_owner"][1]["wilson95"][0] >= 0.60,
        "scored_checkpoint": str(parent),
        "scored_sha": report["parent"],
        "candidate": str(candidate),
        "updated": updated,
        "recipe": EXPANDED_RECIPE if expanded else RECIPE,
        "update_step": STEP,
        "applied_l2": report["applied_l2"],
        "baseline": baseline,
        "trained_decisions": report["trained_decisions"],
        "placement_decisions": report["placement_decisions"],
        "placement_norm": report["placement_norm"],
        "seconds": clock["seconds"],
    }


def run(root, *, check=False, continue_after_target=False, expand_policy=False):
    root = root.resolve(strict=True)
    # 使用已有训练目录的互斥锁，检查模式不产生任何记录。
    with (root.parent / "continued/run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stopped(root) and not check:
            raise InterruptedError("已暂停训练，未启动新对局")
        origin = read(root / "origin.json")
        catalog = local_catalog()
        student, teacher = catalog.select(), catalog.select("firstlight_hog26_legacy")
        student.verify()
        teacher.verify()
        if (
            origin["architecture"] != ARCHITECTURE
            or student.replay_sha256 != origin["student_sha"]
            or teacher.sha256 != origin["teacher_sha"]
        ):
            raise ValueError("训练目录与当前模型清单不一致")
        rounds = read(root / "rounds.json") if (root / "rounds.json").is_file() else []
        if not rounds and "fork" in origin:
            fork = origin["fork"]
            source = (root.parent / fork["run"]).resolve(strict=True)
            number = fork["round"]
            if source.parent != root.parent or source == root or type(number) is not int or number < 1:
                raise ValueError("训练分支必须来自同批归档下的已有轮次")
            history = read(source / "rounds.json")
            if number > len(history):
                raise ValueError("训练分支指定的父轮次尚未验收")
            parent = parent_checkpoint(source, history[:number], student)
            if digest(parent) != fork["sha256"]:
                raise ValueError("训练分支的父权重与登记摘要不符")
        else:
            parent = parent_checkpoint(root, rounds, student)
        number = len(rounds) + 1
        out = next_output(root, number)
        # 旧目录只有显式选择时才迁移，已迁移的续训不能静默退回小模型。
        expanded = expand_policy or bool(
            rounds and rounds[-1].get("recipe") in (LEGACY_EXPANDED_RECIPE, PREVIOUS_EXPANDED_RECIPE, EXPANDED_RECIPE)
        )
        timing_file = root / "phone-timing.json"
        phone_timing = read(timing_file) if timing_file.exists() else None
        validate_phone_timing(phone_timing)
        interface = dict(
            training_inputs(digest(parent), teacher.sha256, expanded=expanded, phone_timing=phone_timing),
            sources=sources(),
        )
        timing_sha = phone_timing["log_sha256"] if phone_timing is not None else None
        target_met = bool(
            rounds and rounds[-1].get("recipe") == interface["recipe"]
            and rounds[-1].get("phone_timing_log_sha256") == timing_sha and rounds[-1]["passed"]
        )
        if check or (target_met and not continue_after_target):
            return dict(
                interface,
                stopped=stopped(root),
                completed=len(rounds),
                next_output=str(out),
                target_met=target_met,
            )
        if shutil.disk_usage(root).free < 4 * 2**30:
            raise RuntimeError("训练分区余量不足")
        seed = new_seed(root.parent)
        if stopped(root):
            raise InterruptedError("准备期间收到暂停请求")
        if sources() != interface["sources"] or digest(parent) != interface["parent"]:
            raise RuntimeError("启动前源码或父权重发生变化")
        write(out.with_suffix(".interface.json"), dict(interface, seed=seed))
        write(
            root / "status.json",
            {
                "stage": "1024 场师生奖励训练",
                "round": number,
                "worlds": WIDTH,
                "updated": time.time(),
                "output": str(out),
            },
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "fl_royale.reward_worker",
                    "--parent",
                    parent,
                    "--out",
                    out,
                    "--seed",
                    str(seed),
                ],
                cwd=REPO,
                env=env,
                check=True,
            )
            if sources() != interface["sources"] or digest(parent) != interface["parent"]:
                raise RuntimeError("训练期间源码或父权重发生变化")
            row = result(out, number, seed, parent, teacher, expanded=expanded, phone_timing=phone_timing)
        except Exception as exc:
            write(
                root / "status.json", {"stage": "未完成", "round": number, "updated": time.time(), "error": repr(exc)}
            )
            raise
        write(root / "rounds.json", [*rounds, row])
        if row["passed"]:
            write(root / "TARGET60.json", row)
        write(
            root / "status.json",
            dict(
                stage="混合训练胜率和手机 AI 阵营镜像区间下界达到目标" if row["passed"] else "已完成本轮",
                **row,
                timestamp=time.time(),
            ),
        )
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="已有的 FL Royale 师生奖励训练目录")
    parser.add_argument("--check", action="store_true", help="只读核验，不启动对局")
    parser.add_argument("--continue-after-target", action="store_true", help="达到目标后也允许从上一轮权重继续")
    parser.add_argument("--expand-policy", action="store_true", help="保留已有权重，为选牌与落点加入残差分支")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.directory, check=args.check, continue_after_target=args.continue_after_target,
                expand_policy=args.expand_policy),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
