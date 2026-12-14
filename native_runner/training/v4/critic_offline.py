"""daybreak critic_offline.py 等价物：expert 数据离线预训 win 头。

Jason 的管线在 PPO 启动前先用 expert 数据集把 critic 的 win 头
（P(win at tick t | 终局胜负)）预训收敛，再让 PPO 的 critic-only 预热
接手——避免价值头从零起步污染早期优势估计。

本实现（与 daybreak 语义对齐）：
  * 数据 = expert-BC manifest 同款 .cril 缓存行（行 outcome ∈
    win/close_loss → 终局标签 1/0）。
  * 前向 = UniversalCardPolicyV4.forward 逐帧复现 recurrent 状态，
    取 ctx.win_value 作为该拍 win logit；BCE 只在 valid 帧上计。
  * 只训 win_head——trunk/priv_encoder/short_head 全冻
    （priv 输入恒零；对手真手牌在 expert 缓存里不可得，
    特权通道留给 PPO critic 阶段在自弈 lane 上训）。
  * 产物 = 完整 actor-critic checkpoint（save_actor_critic_checkpoint
    原样带上游温度/contract），PPO 用 --checkpoint 直接吃。

用法：
    .venv/bin/python -m native_runner.training.v4.critic_offline \
        --checkpoint checkpoints/2_6hog_expert/hog26-specialist1.pt \
        --expert-bc-manifest artifacts/expert-bc-dataset/hog-expert-manifest.json \
        --output checkpoints/2_6hog_expert/hog26-critic-warm.pt \
        --epochs 20 --lr 3e-4 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import torch

from . import training_core
from .cache import load_il_cache_shard
from .checkpoint import (
    load_actor_critic_checkpoint,
    model_config_from_checkpoint_payload,
    save_actor_critic_checkpoint,
)
from .factory import build_production_model_v4


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="daybreak critic_offline：expert 数据预训 win 头")
    p.add_argument("--checkpoint", type=Path, required=True, help="上游 actor-critic checkpoint")
    p.add_argument("--expert-bc-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--train-priv-encoder", action="store_true",
                   help="同时训 priv_encoder（expert 缓存无对手真手牌时无意义）")
    training_core.add_training_core_argument(p)
    return p


def _outcome_target(outcome: str) -> float:
    if outcome == "win":
        return 1.0
    if outcome in ("close_loss", "loss", "draw"):
        return 0.0
    raise ValueError(f"unsupported expert outcome for critic labels: {outcome}")


def _sequence_win_loss(model, sequence, target: float, *, device, autocast_dtype):
    """逐帧 recurrent forward → [T,B] win logits → valid 帧上 BCE。

    返回 (loss_scalar_tensor, n_valid_frames)。action 不进 trunk，
    forward 的 win_value 即 P(win|state_t) 的 logit。
    """
    obs = tuple(o.to_model_input(device) for o in sequence.observations)
    episode_start = sequence.episode_start.to(device)
    valid = sequence.valid_mask.to(device)
    state = model.initial_state(obs[0].batch_size, device=device)
    win_logits = []
    with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                        enabled=device.type == "cuda"):
        for t, ob in enumerate(obs):
            ctx = model.forward(ob, state, episode_start=episode_start[t],
                                critic_priv=None, validate=False)
            win_logits.append(ctx.win_value.float())
            state = ctx.next_state
    logits = torch.stack(win_logits)                      # [T,B]
    labels = torch.full_like(logits, float(target))
    n_valid = int(valid.sum())
    if n_valid <= 0:
        return None, 0
    if training_core.training_ops is not None:
        loss_sum = training_core.training_ops.win_loss_sum(logits, labels, valid.to(logits.dtype))
        return loss_sum / n_valid, n_valid
    per_frame = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none")
    return (per_frame * valid.to(per_frame.dtype)).sum() / n_valid, n_valid


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    training_core.configure_training_core(args.training_core)
    device = torch.device(args.device)
    rng = random.Random(args.seed)
    autocast_dtype = torch.bfloat16

    manifest = json.loads(args.expert_bc_manifest.read_bytes())
    if manifest.get("schema") != "v4-hog-expert-selection.v1":
        raise ValueError("unsupported expert manifest")
    rows = [r for r in manifest["rows"]
            if r.get("cache_status") in ("completed", "trusted_prefix")
            and r.get("outcome") in ("win", "close_loss", "loss", "draw")]
    if not rows:
        raise ValueError("manifest has no critic-eligible expert rows")
    print({"event": "critic_offline_start", "rows": len(rows),
           "wins": sum(1 for r in rows if r["outcome"] == "win"),
           "training_core": args.training_core,
           "checkpoint": str(args.checkpoint)}, flush=True)

    raw_payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_production_model_v4(
        device=device, config=model_config_from_checkpoint_payload(raw_payload), critic_privileged=True,
    )
    payload = load_actor_critic_checkpoint(args.checkpoint, model, map_location=device, payload=raw_payload)
    model.eval()                       # trunk 不进训练态（BN/dropout 保持一致）
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("win_head")
                         or (args.train_priv_encoder and name.startswith("priv_encoder")))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable critic parameters")
    opt = torch.optim.AdamW(trainable, lr=args.lr, eps=1e-5, weight_decay=0.0)

    shards: dict[str, object] = {}
    history = []
    for epoch in range(1, args.epochs + 1):
        order = list(rows)
        rng.shuffle(order)
        epoch_loss, epoch_frames, epoch_rows = 0.0, 0, 0
        t0 = time.time()
        for row in order:
            sp = row["summary_path"]
            if sp not in shards:
                shards[sp] = load_il_cache_shard(sp, verify=True)
            seq = shards[sp].sequence(int(row["sequence_index"]))
            if not bool(seq.episode_start[0, 0]):
                raise ValueError("expert sequence must start at episode boundary")
            target = _outcome_target(row["outcome"])
            opt.zero_grad(set_to_none=True)
            loss, n_valid = _sequence_win_loss(
                model, seq, target, device=device, autocast_dtype=autocast_dtype)
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            opt.step()
            epoch_loss += float(loss) * n_valid
            epoch_frames += n_valid
            epoch_rows += 1
        mean_loss = epoch_loss / max(1, epoch_frames)
        history.append(mean_loss)
        print({"event": "critic_offline_epoch", "epoch": epoch,
               "bce": round(mean_loss, 5), "frames": epoch_frames,
               "rows": epoch_rows, "sec": round(time.time() - t0, 1)},
              flush=True)

    ckpt_id = save_actor_critic_checkpoint(
        args.output,
        model,
        update_step=int(payload.get("update_step", 0)),
        training_stage=str(payload.get("training_stage", "expert")),
        gamma_per_decision=float(payload.get("gamma_per_decision", 0.9997)),
        gae_lambda=payload.get("gae_lambda"),
        extra={
            **dict(payload.get("extra") or {}),
            "critic_offline": {
                "epochs": args.epochs,
                "lr": args.lr,
                "rows": len(rows),
                "bce_history": history,
                "trained": "win_head" + ("+priv_encoder" if args.train_priv_encoder else ""),
                "source_checkpoint": str(args.checkpoint),
                "source_checkpoint_id": payload.get("checkpoint_id"),
                "daybreak_equiv": "critic_offline.py → critic.pt",
            },
        },
    )
    print({"event": "critic_offline_saved", "output": str(args.output),
           "checkpoint_id": ckpt_id, "final_bce": history[-1] if history else None},
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
