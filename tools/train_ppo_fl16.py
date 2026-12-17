"""从自训 V4 权重启动 16.635.1 双边离线 PPO，并核验落盘的对局和模型。"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from native_runner.training.v4.offline_backend_fl16 import FACTORY
from tools.ppo_fl16_common import add_device_options, default_checkpoint, training_device


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_options(parser)
    parser.add_argument("--out", required=True, type=Path, help="训练目录，已有断点时自动续训")
    parser.add_argument("--checkpoint", type=Path, help="本仓自训 V4 权重，默认核对本仓模型目录")
    parser.add_argument("--resume", action="store_true", help="要求已有断点，防止误开新任务")
    rounds = parser.add_mutually_exclusive_group()
    rounds.add_argument("--rounds", type=int, default=4, help="本次增加的轮数，默认 4")
    rounds.add_argument("--updates", type=int, help="目标累计轮数")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="PPO 更新设备，默认 cuda")
    parser.add_argument("--collector-device", choices=("cuda", "cpu"), help="逐拍推理设备，默认 cpu")
    parser.add_argument("--training-core", choices=("cpp", "python"))
    parser.add_argument("--matches-per-update", type=int, help="每轮完整对局数，默认 4")
    parser.add_argument("--ppo-epochs", type=int, help="对每批轨迹的重复优化次数，默认 2")
    parser.add_argument("--pool-frac", type=float, help="每侧从卡组池抽样的概率，默认 0，即公主塔速猪镜像")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--lane-minibatch-size", type=int)
    parser.add_argument("--lane-microbatch-size", type=int)
    parser.add_argument("--sequence-chunk-steps", type=int)
    parser.add_argument("--gate-temperature", type=float)
    parser.add_argument("--action-temperature", type=float)
    parser.add_argument("--continue-temperature", type=float)
    parser.add_argument("--action-mix", type=float)
    return parser.parse_args(argv)


def training_options(args):
    from native_runner.crx_engine.re.ppo_selfplay import _checkpoint_source
    from native_runner.training.v4.run_files import read_training_checkpoint

    defaults = {
        "device": "cuda", "collector_device": "cpu", "seed": 7, "training_core": "cpp", "matches_per_update": 4,
        "pool_frac": 0.0, "ppo_epochs": 2, "lr": 3e-6, "target_kl": 0.02, "lane_minibatch_size": 8,
        "sequence_chunk_steps": 128, "gate_temperature": 1.0, "action_temperature": 0.1,
        "continue_temperature": 1.0, "action_mix": 0.1,
    }
    step = 0
    out = args.out.expanduser().resolve()
    checkpoint = args.checkpoint
    resume = args.resume or any(out.glob("ppo-step-*.pt"))
    if resume:
        last = _checkpoint_source(out, None, True)
        step = int(last.stem.removeprefix("ppo-step-"))
        payload = read_training_checkpoint(last, stage="ppo-selfplay", step=step)
        extra = payload["extra"]
        recipe = extra.get("recipe")
        if not recipe or recipe.get("schema") != "offline-ppo-selfplay.v1":
            raise ValueError("断点没有独立双边训练配方，不能原地续训")
        checkpoint = checkpoint or Path(extra["base_checkpoint"])
        defaults.update({key: recipe[key] for key in defaults if key in recipe})
        defaults.update(recipe["sampling"], ppo_epochs=recipe["epochs"], target_kl=recipe["ppo"]["target_kl"],
                        lane_microbatch_size=recipe["lane_microbatch_size"],
                        gamma=recipe["ppo"]["gamma"], gae_lambda=recipe["ppo"]["gae_lambda"],
                        entropy_coef=recipe["ppo"]["entropy_coefficient"], clip_range=recipe["ppo"]["clip_range"],
                        weight_decay=recipe["weight_decay"])
    else:
        checkpoint = checkpoint or default_checkpoint()
        _checkpoint_source(out, checkpoint, False)
        defaults["lane_microbatch_size"] = None
    target = args.updates if args.updates is not None else step + args.rounds
    if target <= step or args.startup_timeout <= 0:
        raise ValueError(f"--rounds 和启动超时须为正数，--updates 须大于当前轮数 {step}")
    options = ["--offline-backend", FACTORY, "--out", str(out), "--checkpoint",
               str(checkpoint.expanduser().resolve(strict=True)), "--updates", str(target)]
    for name, default in defaults.items():
        value = getattr(args, name, None)
        if value is None:
            value = default
        if resume and value != default:
            raise ValueError(f"续训不能改变 --{name.replace('_', '-')}，原值为 {default}")
        if value is not None:
            options.extend(("--" + name.replace("_", "-"), str(value)))
    if resume:
        options.append("--resume")
    return options


def _clean_temporary_files(out):
    """持有训练锁时只移除原子写入遗留的临时文件，保留全部断点和证据。"""
    from native_runner.training.v4.run_files import training_lock

    with training_lock(out):
        for path in out.glob(".ppo-*.tmp"):
            if (re.fullmatch(r"\.ppo-(?:step-[0-9]{8}\.pt\.|audit-)[0-9a-f]{32}\.tmp", path.name)
                    and not path.is_symlink() and path.is_file()):
                path.unlink(missing_ok=True)


def main(argv=None):
    args = _arguments(argv)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import torch

    from native_runner.crx_engine.re import ppo_selfplay
    from tools.verify_ppo_fl16 import verify_run

    torch.set_num_threads(1)
    options = training_options(args)
    if "cuda" in options and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用 CUDA，新任务可以指定 --device cpu")
    if "--resume" in options:
        verify_run(args.out)
    with training_device(args, args.out.expanduser() / "traces"):
        result = ppo_selfplay.main(options)
        if result:
            return result
    report = verify_run(args.out)
    _clean_temporary_files(args.out.expanduser().resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
