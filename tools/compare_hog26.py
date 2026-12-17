"""用同一批留出对局对比两个速猪策略。整局配对重采样，出牌时机与选牌分开统计。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor

from native_runner.training.v4.policy_session import load_policy_v4, sha256_file
from native_runner.training.v4.tensors import GATE_ACT
from native_runner.training.v4.train_imitation_cache import (
    _compact_layout,
    _iter_loaded_groups,
    _masked_chunk,
    _read_replay_tags,
    _validation_batches,
    build_training_plan,
)
from native_runner.training.v4.training_core import configure_training_core

# 每列保存可相加的总数，按整局重抽后才除以抽中的相应帧数。
_NAMES = (
    "frames",
    "acts",
    "decision_nll",
    "act_decision_nll",
    "gate_nll",
    "gate_brier",
    "predicted_act_rate",
    "card_accuracy",
    "card_and_cell_accuracy",
    "card_within_one_tile",
    "delay_nll",
)
_ACT_METRICS = {"delay_nll", "act_decision_nll", "card_accuracy", "card_and_cell_accuracy", "card_within_one_tile"}


def _chunk(model, sequence, state):
    obs, expert = sequence.observations.flat, sequence.actions.flat
    encoded = model.encode_observation(obs, validate=True, trim_il_padding=True)
    context, state = model.imitation_context(encoded, state, sequence.episode_start, fused_lstm=True)
    trusted = sequence.valid_mask
    if sequence.gate_loss_mask is not None:
        trusted = trusted & sequence.gate_loss_mask
    valid = trusted.flatten()
    play = expert.gate == GATE_ACT
    act = valid & play
    indices = act.nonzero().flatten()
    hits = torch.zeros((obs.batch_size, 3), dtype=torch.bool, device=valid.device)
    if indices.numel():
        # 只给定出牌时机，首张牌和落点由模型联合选择，不把专家卡喂给落点头。
        chosen = model.act_after_preselected_act(obs.index_select(indices), context.index_select(indices)).actions
        same = chosen.candidate_uid[:, 0] == expert.candidate_uid[indices, 0]
        x = chosen.target_cell[:, 0]
        y = expert.target_cell[indices, 0]
        w = model.config.board_width
        d2 = (x % w - y % w).square() + (x // w - y // w).square()
        near = (x == y) | ((x >= 0) & (y >= 0) & (d2 <= 1))
        hits[indices] = torch.stack((same, same & (x == y), same & near), dim=1)
    forced = model._decode(
        obs,
        context,
        sample=False,
        forced_actions=expert,
        gate_temperature=1.0,
        action_temperature=1.0,
        continue_temperature=1.0,
        validate=True,
        skip_wait_actions=True,
    )
    gate_lp = forced.action_components.gate_log_prob.float()
    nll = -forced.log_prob.float()
    rate = torch.where(play, gate_lp.exp(), -gate_lp.expm1())
    delay_nll = -forced.action_components.delay_offset_log_prob.float().sum(-1)
    columns = torch.stack(
        (valid, act, nll, nll.masked_fill(~act, 0), -gate_lp, (rate - play.float()).square(), rate,
         *hits.unbind(1), delay_nll.masked_fill(~act, 0)),
        dim=1,
    ).masked_fill(~valid[:, None], 0)
    return columns.unflatten(0, trusted.shape).double().sum(0).cpu(), state


def _ratios(rows: Tensor) -> dict[str, Tensor]:
    # 旧逐局报告没有延迟列，仍可按原口径计算。
    names = _NAMES[:rows.shape[-1]]
    by_name = dict(zip(names, rows.unbind(-1), strict=True))
    result = {k: by_name[k] / by_name["acts" if k in _ACT_METRICS else "frames"] for k in names[2:]}
    if "delay_nll" in by_name:
        result["timing_nll"] = (by_name["gate_nll"] + by_name["delay_nll"]) / by_name["frames"]
    return result


def paired_report(a: Tensor, b: Tensor, *, seed: int = 71, draws: int = 10000) -> dict:
    if draws <= 0:
        raise ValueError("整局重采样次数必须为正")
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] not in (10, len(_NAMES)) or not torch.equal(a[:, :2], b[:, :2]):
        raise ValueError("两侧逐局有效样本数量不一致")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or min(a[:, :2].sum(0)) <= 0:
        raise ValueError("统计量非有限或无有效样本")
    indices = torch.randint(len(a), (draws, len(a)), generator=torch.Generator().manual_seed(seed))
    left = a[indices].sum(1)
    right = b[indices].sum(1)
    total_a, total_b = _ratios(a.sum(0)), _ratios(b.sum(0))
    keep = left[:, 1] > 0
    boot_a, boot_b = _ratios(left[keep]), _ratios(right[keep])
    result = {}
    for k in total_a:
        diff = boot_b[k] - boot_a[k]
        result[k] = {
            "baseline": float(total_a[k]),
            "candidate": float(total_b[k]),
            "delta": float(total_b[k] - total_a[k]),
            "ci95": torch.quantile(diff, diff.new_tensor([0.025, 0.975])).tolist(),
        }
    return {
        "replays": len(a),
        "frames": int(a[:, 0].sum()),
        "acts": int(a[:, 1].sum()),
        "bootstrap_draws": int(keep.sum()),
        "seed": seed,
        "metrics": result,
    }


@torch.no_grad()
def evaluate_pair(models, plans, *, device, steps=48, lanes=24):
    scores = [defaultdict(lambda: torch.zeros(len(_NAMES), dtype=torch.float64)) for _ in models]
    for _, group, _, _, shards, _, _ in _iter_loaded_groups(
        [(p,) for p in plans],
        first_group=0,
        rank=0,
        shards_per_rank=1,
        dummy_plan=plans[0],
        load_workers=1,
        prefetch=True,
        prefetch_depth=2,
    ):
        for plan in _validation_batches(group[0], lanes):
            states = [model.initial_state(len(plan.sequence_indices), device=device) for model in models]
            longest = max(plan.sequence_lengths)
            for start in range(0, longest, steps):
                (plan,), keep = _compact_layout((plan,), start)
                if keep is not None:
                    states = [s.index_select(torch.tensor(keep, device=device)) for s in states]
                sequence, _ = _masked_chunk(
                    shards,
                    (plan,),
                    start=start,
                    time_steps=min(steps, longest - start),
                    device=device,
                    dummy=False,
                    flat=True,
                )
                sequence.validate()
                tags = [u.replay_tag for u in plan.units for _ in u.sequence_indices]
                for j, model in enumerate(models):
                    rows, states[j] = _chunk(model, sequence, states[j])
                    for tag, row in zip(tags, rows, strict=True):
                        scores[j][tag] += row
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--train-tags", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请选择新的报告文件")
    torch.set_num_threads(4)
    configure_training_core("cpp")
    device = torch.device(args.device)
    if device.type == "cuda":
        # 两侧使用同一精度。训练时的 TF32 与 BF16 会产生小幅数值差异。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    validation = args.holdout / "validation_tags.txt"
    test = args.holdout / "test_tags.txt"
    index = (args.holdout / "index.json").resolve()
    train_tags, val_tags, test_tags = map(_read_replay_tags, (args.train_tags, validation, test))
    if train_tags & (val_tags | test_tags) or val_tags & test_tags:
        parser.error("训练、验证、测试对局不能重叠")
    paths = (args.baseline, args.candidate)
    loaded = []
    indexes = None
    for path in paths:
        extra = torch.load(path, map_location="cpu", weights_only=False)["extra"]
        current = extra["cache_index_sha256"]
        if (
            indexes is not None
            and current != indexes
            or set(current) != set(extra["cache_indexes"])
            or any(sha256_file(Path(p)) != expected for p, expected in current.items())
            or extra["train_tags_sha256"] != sha256_file(args.train_tags)
            or extra["validation_tags_sha256"] != sha256_file(validation)
            or str(index) not in current
        ):
            parser.error("两个检查点必须来自相同的训练对局、验证对局与缓存索引")
        indexes = current
        loaded.append(load_policy_v4(path, device=device))
    tags = test if args.split == "test" else validation
    plans, _ = build_training_plan((index,), tags, manifest_workers=4)
    left, right = evaluate_pair([item.model for item in loaded], plans, device=device)
    if left.keys() != right.keys() or set(left) != _read_replay_tags(tags):
        raise RuntimeError("对比未覆盖所有指定对局")
    ordered = sorted(left)
    report = paired_report(*(torch.stack([table[t] for t in ordered]) for table in (left, right)))
    report.update(
        split=args.split,
        tags_sha256=sha256_file(tags),
        precision="float32",
        device=str(device),
        cache_index_sha256=indexes,
        train_tags_sha256=sha256_file(args.train_tags),
        checkpoints=[item.checkpoint_sha256 for item in loaded],
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    report["columns"] = _NAMES
    report["by_replay"] = {t: [left[t].tolist(), right[t].tolist()] for t in ordered}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
