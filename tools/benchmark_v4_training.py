"""用实际 K 缓存和权重对照两种 V4 训练后端的 CUDA 性能。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch

from native_runner.training.v4.cache import ILCacheChunkRefV1, load_il_cache_shard
from native_runner.training.v4.checkpoint import load_actor_critic_checkpoint
from native_runner.training.v4.distributed_ppo import distributed_ppo_update_v4
from native_runner.training.v4.imitation import ILLossWeightsV4, imitation_loss
from native_runner.training.v4.policy_session import load_policy_v4
from native_runner.training.v4.ppo import PPOConfigV4, StoredRolloutV4
from native_runner.training.v4.train_imitation_cache import (
    ReplayUnitV1,
    ShardTrainingPlanV1,
    _DistributedImitationModule,
    _chunk_ranges,
    _compact_plan,
    _distributed_loss,
    _masked_chunk,
)
from native_runner.training.v4.training_core import configure_training_core


def _measure(step, *, frames: int, warmup: int, updates: int) -> dict[str, float]:
    for index in range(warmup):
        step(index)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    assembly = []
    for index in range(warmup, warmup + updates):
        started = time.perf_counter()
        metrics = step(index)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
        if "rollout_assembly_seconds" in metrics:
            assembly.append(metrics["rollout_assembly_seconds"])
    result = {
        "median_ms": statistics.median(durations) * 1000,
        "frames_s": frames * updates / sum(durations),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "last_loss": float(metrics["total"]),
        "last_gradient_norm": float(metrics["gradient_norm"]),
    }
    if assembly:
        result["assembly_median_ms"] = statistics.median(assembly) * 1000
        result["evaluated_frames_per_update"] = metrics["evaluated_frame_count"]
    return result


def _imitation_step(args, shard, selected, device, *, compact=False, spans=None, fast_il=False):
    model = load_policy_v4(args.checkpoint, device=device).model.train()
    optimizer = torch.optim.AdamW(model.parameters(), fused=True)
    payload = load_actor_critic_checkpoint(
        args.checkpoint, model, optimizer=optimizer, map_location="cpu", restore_rng=args.stage == "il-full",
    )
    extra = (payload.get("extra") or {}) if args.stage == "il-full" else {}
    module = _DistributedImitationModule(model, fast_il=fast_il)
    state = model.initial_state(len(selected), device=device)
    weights = ILLossWeightsV4()
    plan = ShardTrainingPlanV1(args.shard, tuple(
        ReplayUnitV1(row.replay_tag, (index,), (row.length,)) for index, row in selected
    ))

    def step(index: int) -> dict[str, torch.Tensor | int]:
        nonlocal state, plan
        start, steps = spans[index] if spans else (index * args.steps, args.steps)
        if compact:
            plan, state = _compact_plan(plan, state, start)
            steps = min(steps, max(plan.sequence_lengths) - start)
        sequence, count = _masked_chunk(
            (shard,), (plan,), start=start, time_steps=steps, device=device, dummy=False, flat=compact,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            evaluation = module(sequence, state, validate=True, preencode_observations=True)
            losses = imitation_loss(
                sequence, evaluation, weights=weights,
                gate_act_weight=extra.get("gate_act_weight", 8.0),
                gate_prior_correction=extra.get("gate_prior_correction", False),
                trusted_actions_only=extra.get("trusted_actions_only", False),
                delay_neighbor_weight=extra.get("delay_neighbor_weight", 0.2),
            )
            loss, stats = _distributed_loss(losses, weights, world_size=1)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("模仿学习损失出现非有限值")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("模仿学习梯度出现非有限值")
        optimizer.step()
        state = evaluation.final_state.detach()
        return {"total": loss.detach(), "gradient_norm": norm.detach(), "counts": stats[1],
                "frames": count, "computed": sequence.batch_size * steps}

    return step


def _compare_full_groups(args, shard, device):
    """从同一检查点交错测量完整变长批次，包含尾段、反传与优化器更新。"""
    configure_training_core("cpp")
    selected = list(enumerate(shard.descriptors))[:args.batch]
    if len(selected) != args.batch:
        raise ValueError("分片中的轨迹数不足")
    frames = sum(row.length for _, row in selected)
    plan = ShardTrainingPlanV1(args.shard, tuple(
        ReplayUnitV1(row.replay_tag, (i,), (row.length,)) for i, row in selected
    ))
    scaling = args.compare_steps is not None

    def variant(candidate):
        steps = args.compare_steps if candidate and scaling else args.steps
        spans = list(_chunk_ranges((plan,), steps, args.max_time_steps if candidate else None))
        compact = scaling or candidate or args.fast_il
        return _imitation_step(
            args, shard, selected, device, compact=compact, spans=spans if compact else None,
            fast_il=args.fast_il and candidate,
        ), len(spans), steps

    for candidate in (False, True):
        step, updates, _ = variant(candidate)
        for i in range(min(updates, args.warmup)):
            step(i)
        del step
    reference = None
    durations = {False: [], True: []}
    for candidate in (False, True, True, False):
        step, updates, steps = variant(candidate)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        rows = [step(i) for i in range(updates)]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        durations[candidate].append(elapsed)
        counts = torch.stack([r["counts"] for r in rows]).cpu()
        losses = torch.stack([r["total"] for r in rows]).cpu()
        if sum(r["frames"] for r in rows) != frames:
            raise RuntimeError("训练帧数与分片不一致")
        if scaling:
            counts = counts.sum(0)
        if reference is None:
            reference = counts, losses
        torch.testing.assert_close(counts, reference[0], rtol=0, atol=0)
        print(json.dumps({
            "compact": scaling or candidate or args.fast_il, "fast_il": args.fast_il and candidate,
            "steps": steps, "updates": updates, "frames": frames,
            "computed": sum(r["computed"] for r in rows), "seconds": elapsed, "frames_s": frames / elapsed,
            "loss_mean": losses.mean().item(), "loss_abs_diff_mean": None if scaling else (losses - reference[1]).abs().mean().item(),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        }), flush=True)
        del step
    print(json.dumps({"speedup": sum(durations[False]) / sum(durations[True])}), flush=True)


def _sample_rollout(args, shard, selected, device) -> StoredRolloutV4:
    model = load_policy_v4(args.checkpoint, device=device).model.eval()
    references = [ILCacheChunkRefV1(index, 0, args.steps) for index, _ in selected]
    sequence = shard.load_batch(references, time_steps=args.steps).sequence
    observations = tuple(item.to_storage() for item in sequence.observations)
    initial_state = model.initial_state(len(selected), device=device)
    state = initial_state
    actions, log_probs, values = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for observation in observations:
            output = model.sample_for_ppo_rollout(observation.to_model_input(device), state)
            actions.append(output.actions.to("cpu"))
            log_probs.append(output.log_prob.float().cpu())
            values.append(output.value.float().cpu())
            state = output.next_state
    value = torch.stack(values)
    valid = torch.ones_like(value, dtype=torch.bool)
    valid[max(1, args.steps * 2 // 3):, 1::2] = False
    terminal = torch.zeros_like(valid)
    terminal[valid.sum(dim=0) - 1, torch.arange(len(selected))] = True
    results = torch.where(torch.arange(len(selected)) % 2 == 0, 1.0, -1.0)
    return StoredRolloutV4(
        observations=observations, actions=tuple(actions), episode_start=sequence.episode_start,
        valid_mask=valid, behavior_log_prob=torch.stack(log_probs), behavior_value=value, next_value=value.roll(-1, 0),
        rewards=torch.where(terminal, results, 0.0), terminated=terminal, truncated=torch.zeros_like(terminal),
        initial_state=initial_state, gate_temperature=model.ppo_gate_temperature,
        action_temperature=model.ppo_action_temperature, continue_temperature=model.ppo_continue_temperature,
        policy_state_id="cuda-benchmark", action_mix=model.ppo_action_mix,
        episode_result=results, episode_win=results > 0,
    )


def _ppo_step(args, rollout, device):
    model = load_policy_v4(args.checkpoint, device=device).model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    config = PPOConfigV4(gamma=0.9997)

    def step(_index: int) -> dict[str, float]:
        return distributed_ppo_update_v4(
            model, optimizer, rollout, epochs=1, lane_minibatch_size=rollout.batch_size,
            lane_microbatch_size=min(2, rollout.batch_size), sequence_chunk_steps=args.chunk_steps,
            config=config, autocast_dtype=torch.bfloat16, validate=False,
        )[0]

    return step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("il", "il-full", "ppo"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shard", type=Path, default=Path("artifacts/K/cache/hog-shard-000000.cril.json"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--fast-il", action="store_true", help="在完整分片对照中为实验组开启裁剪与融合循环")
    parser.add_argument("--compare-steps", type=int, help="完整分片测速时对照两种紧凑批次的基础时间窗")
    parser.add_argument("--max-time-steps", type=int, help="对照组新时间窗的自适应上限")
    parser.add_argument("--chunk-steps", type=int, default=32, help="PPO 循环反传的时间块长度")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--backends", choices=("python", "cpp"), nargs="+", default=("python", "cpp"))
    parser.add_argument("--deterministic", action="store_true", help="使用确定性 CUDA 算子做数值对照")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = {"il": 32, "il-full": 24, "ppo": 96}[args.stage]
    if min(args.batch, args.steps, args.chunk_steps, args.updates) <= 0 or args.warmup < 0:
        parser.error("批量、步数及计时次数必须为正，预热次数不能为负")
    if args.fast_il and args.stage != "il-full":
        parser.error("--fast-il 仅用于 il-full")
    if args.compare_steps is not None and (args.stage != "il-full" or args.compare_steps < 1):
        parser.error("--compare-steps 仅用于 il-full 且必须为正")
    if args.max_time_steps is not None and (args.compare_steps is None or args.max_time_steps < args.compare_steps):
        parser.error("需要指定 --compare-steps 且时间窗上限不能小于该值")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        parser.error("此基准需要可用的 CUDA")

    torch.set_num_threads(4)
    torch.manual_seed(71)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda", torch.cuda.current_device())
    shard = load_il_cache_shard(args.shard)
    if args.stage == "il-full":
        _compare_full_groups(args, shard, device)
        return
    required = args.steps * (args.warmup + args.updates) if args.stage == "il" else args.steps
    selected = [(index, row) for index, row in enumerate(shard.descriptors) if row.length >= required][:args.batch]
    if len(selected) != args.batch:
        parser.error(f"当前分片仅有 {len(selected)} 条长度至少为 {required} 的序列")
    rollout = _sample_rollout(args, shard, selected, device) if args.stage == "ppo" else None
    frames = int(rollout.valid_mask.sum()) if rollout is not None else args.batch * args.steps
    for backend in args.backends:
        configure_training_core(backend)
        torch.manual_seed(71)
        step = _imitation_step(args, shard, selected, device) if rollout is None else _ppo_step(args, rollout, device)
        metrics = _measure(step, frames=frames, warmup=args.warmup, updates=args.updates)
        del step
        print(json.dumps({
            "stage": args.stage, "backend": backend, "device": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "batch": args.batch, "steps": args.steps, "updates": args.updates,
            **({"chunk_steps": args.chunk_steps} if rollout is not None else {}),
            "frames_per_update": frames, "deterministic": args.deterministic, **metrics,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
