"""FL16 单轮师生奖励训练，在训练对局中核验双方出手。"""

import argparse
import shutil
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from native_runner.training.replay252k import arena_runtime, x86_arena
from native_runner.training.replay252k.export import write_mobile_weights
from native_runner.training.replay252k.skills import expand
from native_runner.training.v4 import parallel_fl16 as batch
from native_runner.training.v4.ppo_runtime import ppo_environment_config_v4

from .models import digest, local_catalog
from .phone_timing import validate as validate_phone_timing
from .reward_audit import BattleAudit, parity_summary, summarize, verify_audit
from .reward_match import TeacherDraws, opponent_for, score_summary, win_summary
from .rewards import EXPANDED_PARAMETERS, EXPANDED_RECIPE, PARAMETERS, GradientBatch
from .student_batch import BatchedPolicy, StudentInference
from .train_rewards import read, sources, stopped, training_inputs, verified_games, write
from .training import REWARD, WIDTH, TrainingPolicy, reward_game, training_plan


def check_history_world(index):
    # 世界阵营按奇偶交替。每 32 局固定抽检两个世界，覆盖两种坐标方向。
    return index % 32 in (2 * (index // 32 % 8), 17 + 2 * (index // 32 % 8))


def collect(out, seed, parent, teacher, *, grad, installed=None, phone_timing=None):
    layout = batch.REWARD_TRAINING
    evaluation = installed is not None
    if evaluation != (grad is None):
        raise ValueError("独立评估需要冻结的安装包权重，奖励训练需要梯度收集器")
    plan = training_plan(seed, evaluation=evaluation)
    teacher.verify()
    out.mkdir()
    before = digest(parent)
    state = torch.load(parent, map_location="cpu", weights_only=True)
    expanded = "policy_expansion" in state if evaluation else grad.expanded
    inputs = dict(training_inputs(before, teacher.sha256, expanded=expanded, phone_timing=phone_timing), seed=seed)
    if evaluation:
        inputs.update(scope="independent_phone_side_hog26", opponent_schedule=["hog26"], installed=installed[0])
    write(out / "inputs.json", inputs)
    if not evaluation and expanded:
        state = expand(state, before)
    elif not evaluation and "policy_expansion" in state:
        raise ValueError("扩容模型不能按旧配方更新")
    # 仍走端上完整导出和反序列化。父权重已有摘要和路径，无需每轮再保存一份副本。
    with BytesIO() as buffer:
        write_mobile_weights(state, buffer, tactics=True)
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as archive:
            weights = dict(archive)
    if evaluation:
        with np.load(BytesIO(installed[1]), allow_pickle=False) as archive:
            if set(archive.files) != weights.keys():
                raise ValueError("手机权重字段与评估导出不一致")
            for key, value in weights.items():
                np.testing.assert_array_equal(value, archive[key], strict=True, err_msg=key)
            weights = dict(archive)
    games = out / "reward-games"
    games.mkdir()

    def load_teacher():
        return teacher.load("cuda").model

    def job(i, env):
        student = BatchedPolicy(weights, check_history=check_history_world(i))
        opponent = "hog26" if evaluation else opponent_for(i)
        row = reward_game(
            env, *plan[i], student=student, audit=BattleAudit(), opponent=opponent, phone_timing=phone_timing,
        )
        verify_audit(row)
        collected = student.finish(row, evaluate=evaluation)
        if not evaluation:
            grad.add(i, row, *collected)
        write(games / f"{i:04}.json", row, compact=True)

    def progress(stage, active, windows, seconds):
        write(
            out / "progress.json",
            {"stage": stage, "active": active, "worlds": layout.width, "windows": windows, "seconds": seconds},
        )

    config = ppo_environment_config_v4(shaping_beta=0.0, margin=0.0)
    with x86_arena.independent(out / "arena", arena_runtime.baseline()) as (native, runtime, recheck):
        if runtime["backend"]["offline_only"] is not True:
            raise RuntimeError("仅允许独立离线训练")
        timing = batch.run(
            native,
            config,
            job,
            load_teacher,
            progress,
            layout=layout,
            teacher_draws=TeacherDraws([s for s, _ in plan]),
            load_student=lambda: StudentInference(state, weights["ids"], layout.width),
        )
        recheck()
    if digest(parent) != before or digest(teacher.checkpoint) != teacher.sha256:
        raise ValueError("采集期间权重变化")
    rows, scores = verified_games(out, plan, timing, evaluation=evaluation, phone_timing=phone_timing)
    timing.update(parity_summary(rows))
    report = summarize(rows)
    if not evaluation and not report["student"]["spell_placement"]["with_alternatives"]:
        raise ValueError("没有可区分落点的已执行法术监督")
    write(out / "interface-audit.json", report)
    return (
        dict(
            inputs,
            wins=scores["win"],
            draws=scores["draw"],
            losses=scores["loss"],
            timing=timing,
            interface=report,
            by_opponent={"hog26": win_summary(rows)} if evaluation else score_summary(rows),
        ),
        runtime,
        state,
        rows,
    )


def apply_gradient(state, delta):
    """更新策略输出及已启用的残差分支，记录 FP32 写回后的实际步幅。"""
    heads = dict(state["rl_heads"])
    changed = []
    squared = rounding = proposed = 0.0
    parameters = EXPANDED_PARAMETERS if "policy_expansion" in state else PARAMETERS
    if delta.keys() != set(parameters):
        raise ValueError("梯度与策略层参数集合不一致")
    for key in parameters:
        before = heads[key]
        step = torch.from_numpy(delta[key])
        if before.dtype != torch.float32 or step.shape != before.shape or not torch.isfinite(step).all():
            raise ValueError("策略层更新的形状、精度或取值异常")
        after = before + step
        if not torch.isfinite(after).all():
            raise ValueError("策略层写入后存在非有限值")
        proposed += step.double().square().sum().item()
        actual = after.double() - before.double()
        squared += actual.square().sum().item()
        rounding += (actual - step).square().sum().item()
        if not torch.equal(before, after):
            heads[key] = after
            changed.append(key)
    return heads, {
        "updated": bool(changed),
        "updated_parameters": changed,
        "proposed_l2": proposed**0.5,
        "applied_l2": squared**0.5,
        "rounding_l2": rounding**0.5,
    }


def train(out, seed, parent, teacher, *, expanded=False, phone_timing=None):
    started = time.monotonic()
    layout = batch.REWARD_TRAINING
    grad = GradientBatch(layout.workers, layout.span, expanded=expanded)
    report, runtime, state, rows = collect(out, seed, parent, teacher, grad=grad, phone_timing=phone_timing)
    before = time.monotonic()
    delta, stats = grad.update(rows)
    heads, changes = apply_gradient(state, delta)
    if changes["updated"] != (stats["gradient_norm"] > 0):
        raise ValueError("非零更新未写入策略层")
    report["timing"]["gradient_seconds"] = time.monotonic() - before
    report.update(
        stats,
        **changes,
        schema=report["recipe"],
        training_games=WIDTH,
        reward=REWARD,
        decisions=sum(r["decisions"] for r in rows),
        trained_decisions=sum(r["trained_decisions"] for r in rows),
        placement_decisions=sum(r["placement_decisions"] for r in rows),
    )
    target = out / "batch-1024"
    target.mkdir()
    candidate, mobile = target / "candidate.pt", target / "candidate-mobile.npz"
    if report["updated"]:
        torch.save(dict(state, rl_heads=heads, terminal_reward_training=report), candidate)
    else:
        shutil.copyfile(parent, candidate)
    reloaded = torch.load(candidate, map_location="cpu", weights_only=True)
    write_mobile_weights(reloaded, mobile, tactics=True)
    with np.load(mobile, allow_pickle=False) as portable:
        policy = TrainingPolicy(portable)
        # 若首次迁移碰到全零梯度，沿用原断点，下一轮仍按扩容配方重新初始化。
        if not policy.skills or policy.expanded != ("policy_expansion" in reloaded):
            raise ValueError("端上模型缺少技能头或扩容分支不符")
        if report["updated"] and policy.expanded != expanded:
            raise ValueError("发生更新的模型未使用计划的策略结构")
        for key in (EXPANDED_PARAMETERS if policy.expanded else PARAMETERS):
            np.testing.assert_array_equal(portable[key], heads[key].numpy())
    write(target / "report.json", report)
    audit = {
        "games": WIDTH,
        "terminal": WIDTH,
        "capped": 0,
        "runtime": runtime,
        "checkpoint_sha": digest(candidate),
        "mobile_sha": digest(mobile),
    }
    write(out / "wall-clock.json", {"completed": True, "seconds": time.monotonic() - started, "audit": audit})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--parent", type=Path, required=True, help="由单轮入口提供已核验的父权重")
    args = parser.parse_args()
    if stopped(args.out.parent):
        raise InterruptedError("已暂停训练，未启动新对局")
    catalog = local_catalog()
    student, teacher = catalog.select(), catalog.select("firstlight_hog26_legacy")
    student.verify()
    interface = read(args.out.with_suffix(".interface.json"))
    expanded = interface["recipe"] == EXPANDED_RECIPE
    phone_timing = interface["phone_timing"]
    validate_phone_timing(phone_timing)
    expected = dict(
        training_inputs(digest(args.parent), teacher.sha256, expanded=expanded, phone_timing=phone_timing),
        sources=sources(), seed=args.seed,
    )
    if stopped(args.out.parent) or interface != expected:
        raise RuntimeError("已停训或本轮输入与启动记录不符")
    if phone_timing is None:
        train(args.out, args.seed, args.parent, teacher, expanded=expanded)
    else:
        train(args.out, args.seed, args.parent, teacher, expanded=expanded, phone_timing=phone_timing)


if __name__ == "__main__":
    main()
