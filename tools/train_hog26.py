"""用已重建的速猪分片训练，按整局验证集选优后只评估一次留出集。"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from native_runner.training.v4.cache import load_il_cache_index
from native_runner.training.v4.run_files import training_lock
from native_runner.training.v4.train_imitation_cache import _read_replay_tags
from tools.recover_hog26 import verify_checkpoint


def prepare_splits(caches, holdout, excluded):
    contract = load_il_cache_index(holdout / "index.json")["contract"]
    if (contract.get("action_receipt") != "single-deploy-elixir-debit-v1"
            or contract.get("expert_timing") != "baked-issue-v1"
            or contract.get("lanes") != "hog-owner-only"):
        raise ValueError("需要经过指令时间对齐和扣费核验的速猪分片")
    train = set()
    for cache in caches:
        if load_il_cache_index(cache / "index.json")["contract"] != contract:
            raise ValueError("训练集与留出集的缓存来源或重建方式不同")
        tags = _read_replay_tags(cache / "train_tags.txt")
        if train & tags:
            raise ValueError("多个训练缓存包含相同对局")
        train.update(tags)
    validation = _read_replay_tags(holdout / "validation_tags.txt")
    test = _read_replay_tags(holdout / "test_tags.txt")
    if train & (validation | test) or validation & test:
        raise ValueError("训练、验证或测试集存在重复对局")
    for path in excluded:
        if _read_replay_tags(path) & (train | validation | test):
            raise ValueError(f"划分包含已排除的历史对局 {path}")
    return train, validation, test


def check_timing(row):
    acts, waits = row["gate_act_frames"], row["gate_wait_frames"]
    if (min(acts, waits) <= 0 or row.get("delay_count") != acts
            or any(row.get(k) is None or not math.isfinite(row[k]) or row[k] < 0
                   for k in ("gate_nll", "delay", "timing_nll"))):
        raise ValueError("出手时机验证样本不完整或指标异常")
    if not math.isclose(row["timing_nll"], row["gate_nll"] + row["delay"] * acts / (acts + waits)):
        raise ValueError("出手时机验证分数不一致")


def select_checkpoint(rows, epochs, *, timing=False):
    checkpoints = {r["update_step"]: r for r in rows if r["event"] == "checkpoint" and r["next_group"] == 0}
    scores = [r for r in rows if r["event"] == "validation"]
    if [r["epoch"] for r in scores] != list(range(epochs)):
        raise ValueError("验证轮次不完整")
    for r in scores:
        if (not all(math.isfinite(r[key]) for key in ("decision_nll", "act_decision_nll"))
                or min(r["gate_act_frames"], r["gate_wait_frames"]) <= 0):
            raise ValueError("验证指标无效或缺少出牌、等待样本")
        if checkpoints.get(r["update_step"], {}).get("next_epoch") != r["epoch"] + 1:
            raise ValueError("验证结果与检查点不匹配")
    if timing:
        for row in scores:
            check_timing(row)
        if len({(row["gate_act_frames"], row["gate_wait_frames"]) for row in scores}) != 1:
            raise ValueError("各轮时机验证的可信帧数不一致")
        best = min(scores, key=lambda r: (r["timing_nll"], r["decision_nll"], r["act_decision_nll"]))
    else:
        best = min(scores, key=lambda r: (r["decision_nll"], r["act_decision_nll"]))
    return best, checkpoints[best["update_step"]]


def _keep_selected(out, rows, checkpoint, command):
    """仅在独立测试成功后清理本次训练日志明确列出的中间权重。"""
    scores = [json.loads(line) for line in (out / "test/train-metrics.jsonl").read_text().splitlines()]
    if (len(scores) != 1 or scores[0].get("event") != "validation"
            or scores[0]["update_step"] != checkpoint["update_step"]
            or min(scores[0]["gate_act_frames"], scores[0]["gate_wait_frames"]) <= 0
            or not all(math.isfinite(scores[0][k]) for k in ("decision_nll", "act_decision_nll"))):
        raise ValueError("测试结果无效或与选定权重不一致，保留全部检查点")
    selected = verify_checkpoint(out, checkpoint, command)
    if not (out / "best.pt").samefile(selected):
        raise ValueError("最优权重链接不匹配，保留全部检查点")
    # 全部检查完成之前不删除文件。验证器会拒绝外部路径、软链接和不匹配的训练记录。
    paths = {verify_checkpoint(out, row, command) for row in rows if row["event"] == "checkpoint"}
    for path in paths - {selected}:
        path.unlink()


def _local_command(command):
    """兼容旧版单卡启动命令，训练参数须保持一致。"""
    result = list(command)
    if result[1:6] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1", "--module"]:
        result[1:6] = ["-m"]
    for index, token in enumerate(result):
        if token in ("--index", "--validation-tags"):
            result[index + 1] = str(Path(result[index + 1]).resolve())
    return result


def resume_command(out, command, train):
    """只在完整落盘边界续训，避免覆盖历史指标或混合不同训练方案。"""
    if (out / "selection.json").exists() or (out / "test").exists():
        raise ValueError("已进入选优或测试阶段")
    if _local_command(json.loads((out / "command.json").read_text())) != _local_command(command):
        raise ValueError("续训参数与原训练命令不一致")
    if _read_replay_tags(out / "train_tags.txt") != train:
        raise ValueError("续训训练集与原训练集不一致")
    row = json.loads((out / "train-metrics.jsonl").read_text().splitlines()[-1])
    if row["event"] != "checkpoint":
        raise ValueError("日志末尾不是已完成的检查点")
    path = out / f"checkpoint-step-{row['update_step']:08d}.pt"
    if str(path) != row["path"] or not path.is_file():
        raise ValueError("当前训练目录缺少匹配的检查点")
    return command + ["--resume", str(path)]


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, action="append", required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards-per-rank", type=int, default=1, help="单卡每组并行训练的缓存分片数")
    parser.add_argument("--time-steps", type=int, default=24, help="每次更新的时间步数")
    parser.add_argument("--prefetch-shards", action=argparse.BooleanOptionalAction, default=None,
                        help="后台加载下一组分片，默认仅单分片开启")
    parser.add_argument("--max-time-steps", type=int, help="尾段自适应时间窗上限，默认保持固定时间窗")
    parser.add_argument("--balance-chunks", action="store_true", help="均衡尾段有效批量")
    parser.add_argument("--fast-il", action="store_true", help="裁剪空尾列并融合循环计算")
    parser.add_argument("--delay-phase", action="store_true", help="按当前决策窗学习延迟偏置")
    parser.add_argument("--lane-graph", action="store_true", help="单动作速猪训练使用稀疏批次和 CUDA 图")
    parser.add_argument("--average-last-epoch", action="store_true", help="末轮按分片组等权平均模型参数")
    encoder = parser.add_mutually_exclusive_group()
    encoder.add_argument("--light-encoder", action="store_true", help="使用轻量关系编码器")
    encoder.add_argument("--lane-encoder", action="store_true", help="使用分路编码器，按需计算落点")
    batching = parser.add_mutually_exclusive_group()
    batching.add_argument("--prefetch-chunks", action="store_true", help="后台预组装下一时间块")
    batching.add_argument("--stage-shard", action="store_true", help="整片送入显存后按时间取批")
    parser.add_argument("--resident-gib", type=float, help="跨轮复用压缩分片的显存预算，单位 GiB，设为 0 关闭")
    parser.add_argument("--prefetch-depth", type=int, help="并行预读分片组数，保持训练顺序")
    parser.add_argument("--timing-weight", type=float, help="按出手门和延迟选轮，并指定两项损失倍率")
    parser.add_argument("--delay-neighbor-weight", type=float, help="出牌延迟相邻档位的平滑权重")
    parser.add_argument("--opponent-weight", type=float, help="对手圣水、牌序和后续出牌的平均损失权重")
    parser.add_argument("--anticipation-weight", type=float, help="从当前记忆预测后续出牌的辅助损失权重")
    parser.add_argument("--validation-lanes", type=int, help="验证和测试每批最多处理的轨迹数")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--cosine-min-lr", type=float)
    parser.add_argument(
        "--location-head-stable", action=argparse.BooleanOptionalAction, default=True,
        help="启用位置头数值稳定化（fp32+有界FiLM+QK-Norm），默认开启以防多轮发散",
    )
    parser.add_argument("--stop-after-groups", type=int, help="本次完成指定组数即保存并暂停")
    parser.add_argument("--resume", action="store_true", help="从原目录日志末尾的完整检查点续训")
    parser.add_argument("--keep-best-only", action="store_true", help="独立测试成功后只保留本次选优的权重")
    args = parser.parse_args()
    if args.stop_after_groups is not None and args.stop_after_groups < 1:
        parser.error("暂停组数必须为正")
    if args.validation_lanes is not None and args.validation_lanes < 2:
        parser.error("验证至少需要容纳一局双侧轨迹")
    if min(args.shards_per_rank, args.time_steps) <= 0:
        parser.error("分片数和时间步数必须为正")
    if args.max_time_steps is not None and args.max_time_steps < args.time_steps:
        parser.error("时间窗上限不能小于基础时间窗")
    if args.balance_chunks and args.max_time_steps is None:
        parser.error("--balance-chunks 需要 --max-time-steps")
    if args.stage_shard and args.shards_per_rank != 1:
        parser.error("显存取批要求每组单个分片")
    if args.resident_gib is not None and (
        not math.isfinite(args.resident_gib) or args.resident_gib < 0 or not args.stage_shard
    ):
        parser.error("常驻缓存需要启用 --stage-shard 并指定非负的有限预算")
    if args.prefetch_depth is not None and args.prefetch_depth < 1:
        parser.error("预读组数必须为正")
    if args.timing_weight is not None and not (math.isfinite(args.timing_weight) and args.timing_weight > 0):
        parser.error("时机权重必须是有限正数")
    if args.delay_neighbor_weight is not None and not 0 <= args.delay_neighbor_weight <= 1 / 3:
        parser.error("延迟平滑权重必须在 0 到 1/3 之间")
    if args.opponent_weight is not None and not (
        args.lane_encoder and args.fast_il and math.isfinite(args.opponent_weight) and args.opponent_weight >= 0
    ):
        parser.error("对手监督需要 --lane-encoder、--fast-il 和非负的有限权重")
    if args.anticipation_weight is not None and not (
        args.lane_encoder and args.fast_il and math.isfinite(args.anticipation_weight) and args.anticipation_weight >= 0
    ):
        parser.error("后续出牌监督需要 --lane-encoder、--fast-il 和非负的有限权重")
    if args.lane_graph and not (args.lane_encoder and args.stage_shard and args.fast_il and args.anticipation_weight):
        parser.error("--lane-graph 需要 --lane-encoder、--stage-shard、--fast-il 和正的预判权重")
    if args.average_last_epoch and args.cosine_min_lr is None:
        parser.error("--average-last-epoch 需要 --cosine-min-lr")
    train, validation, test = prepare_splits(args.cache, args.holdout, args.exclude)
    out = args.out.resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    with training_lock(out) as lock:
        timing = run_training(args, out, train, validation, test, lock.fileno())
        # 单次调用从检查参数到完成清理。暂停与续训分开记，避免误把续训尾段当作完整训练耗时。
        timing.update(elapsed_s=time.monotonic() - started, resume=args.resume)
        with (out / "timing.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(timing), file=log)
    print(f"本次调用耗时 {timing['elapsed_s']:.1f} 秒", flush=True)


def run_training(args, out, train, validation, test, lock_fd):
    tags = out / "train_tags.txt"
    print(f"整局划分  训练 {len(train)}  验证 {len(validation)}  测试 {len(test)}", flush=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    common = [
        sys.executable, "-m", "native_runner.training.v4.train_imitation_cache",
        "--train-tags", str(tags), "--expected-world-size", "1", "--shards-per-rank", str(args.shards_per_rank),
        "--torch-threads", "4", "--seed", "71", "--time-steps", str(args.time_steps), "--manifest-workers", "4",
    ]
    if args.delay_phase:
        common.append("--delay-phase")
    if args.fast_il:
        common.append("--fast-il")
    if args.light_encoder:
        common.append("--light-encoder")
    if args.lane_encoder:
        common.append("--lane-encoder")
    if args.prefetch_depth is not None:
        common.extend(["--prefetch-depth", str(args.prefetch_depth)])
    if args.validation_lanes is not None:
        common.extend(["--validation-lanes", str(args.validation_lanes)])
    for directory in [*args.cache, args.holdout]:
        common.extend(["--index", str(directory.resolve() / "index.json")])
    command = common + [
        "--output-dir", str(out), "--validation-tags", str(args.holdout.resolve() / "validation_tags.txt"),
        "--epochs", str(args.epochs), "--gate-act-weight", "8", "--gate-prior-correction",
        "--learning-rate", str(args.learning_rate), "--save-every-groups", "48",
    ]
    if args.max_time_steps is not None:
        command.extend(["--max-time-steps", str(args.max_time_steps)])
    if args.lane_graph:
        command.append("--lane-graph")
    if args.average_last_epoch:
        command.append("--average-last-epoch")
    if args.balance_chunks:
        command.append("--balance-chunks")
    if args.prefetch_chunks:
        command.append("--prefetch-chunks")
    if args.stage_shard:
        command.append("--stage-shard")
    if args.resident_gib is not None:
        command.extend(["--resident-gib", str(args.resident_gib)])
    if args.resume and args.timing_weight is None:
        original = json.loads((out / "command.json").read_text())
        if "--timing-weight" in original:
            args.timing_weight = float(original[original.index("--timing-weight") + 1])
    if args.timing_weight is not None:
        command.extend(["--timing-weight", str(args.timing_weight)])
    if args.delay_neighbor_weight is not None:
        command.extend(["--delay-neighbor-weight", str(args.delay_neighbor_weight)])
    if args.opponent_weight is not None:
        command.extend(["--opponent-weight", str(args.opponent_weight)])
    if args.anticipation_weight is not None:
        command.extend(["--anticipation-weight", str(args.anticipation_weight)])
    if args.prefetch_shards is not None:
        command.append("--prefetch-shards" if args.prefetch_shards else "--no-prefetch-shards")
    if args.cosine_min_lr is not None:
        command.extend(["--cosine-min-lr", str(args.cosine_min_lr), "--warmup-steps", str(args.warmup_steps)])
    if args.location_head_stable:
        command.append("--location-head-stable")
    if args.resume:
        command = resume_command(out, command, train)
        row = json.loads((out / "train-metrics.jsonl").read_text().splitlines()[-1])
        verify_checkpoint(out, row, command)
    else:
        tags.write_text("".join(t + "\n" for t in sorted(train)), encoding="utf-8")
        (out / "command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2))
    if args.stop_after_groups is not None:
        command = command + ["--stop-after-groups", str(args.stop_after_groups)]
    started = time.monotonic()
    subprocess.run(command, check=True, pass_fds=(lock_fd,))
    timing = {"train_validation_s": time.monotonic() - started, "completed": False}
    rows = [json.loads(line) for line in (out / "train-metrics.jsonl").read_text().splitlines()]
    if args.stop_after_groups is not None and rows[-1]["event"] == "checkpoint" and rows[-1]["next_epoch"] < args.epochs:
        print(f"已在第 {rows[-1]['update_step']} 步保存并暂停，可用 --resume 续训", flush=True)
        return timing
    best, checkpoint = select_checkpoint(rows, args.epochs, timing=args.timing_weight is not None)
    verify_checkpoint(out, checkpoint, command)
    selection = {"validation": best, "checkpoint": checkpoint,
                 "criterion": "timing_nll" if args.timing_weight is not None else "decision_nll"}
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    (out / "best.pt").symlink_to(Path(checkpoint["path"]).name)
    started = time.monotonic()
    subprocess.run(common + [
        "--output-dir", str(out / "test"), "--validation-tags", str(args.holdout.resolve() / "test_tags.txt"),
        "--evaluate-checkpoint", checkpoint["path"],
    ], check=True, pass_fds=(lock_fd,))
    timing.update(test_s=time.monotonic() - started, selected_epoch=best["epoch"] + 1)
    if args.timing_weight is not None:
        check_timing(json.loads((out / "test/train-metrics.jsonl").read_text()))
    if args.keep_best_only:
        _keep_selected(out, rows, checkpoint, command)
    print(f"训练和独立测试完成，选用第 {best['epoch'] + 1} 轮权重 {out / 'best.pt'}", flush=True)
    return {**timing, "completed": True}


if __name__ == "__main__":
    main()
