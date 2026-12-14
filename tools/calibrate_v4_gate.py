"""用互斥的完整回放校准 V4 出牌门，导出可直接加载的 checkpoint。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import torch

from native_runner.training.v4.checkpoint import (
    load_actor_critic_checkpoint,
    model_config_from_checkpoint_payload,
    save_actor_critic_checkpoint,
)
from native_runner.training.v4.factory import build_production_model_v4
from native_runner.training.v4.gate_calibration import apply_to_gate_head, calibration_rows, compare_gate, select_gate
from native_runner.training.v4.policy_session import resolve_v4_checkpoint, sha256_file
from native_runner.training.v4.train_imitation_cache import (
    _DistributedImitationModule, _evaluate_cache, _read_replay_tags, build_training_plan,
)
from native_runner.training.v4.training_core import configure_training_core


def _evaluate(model, plans, *, device, time_steps):
    samples = defaultdict(list)

    def collect(tags, sequence, evaluation):
        rows, trusted = calibration_rows(sequence, evaluation)
        for lane, tag in enumerate(tags):
            selected = rows[trusted[:, lane], lane]
            if len(selected):
                samples[tag].append(selected)

    metrics = _evaluate_cache(
        _DistributedImitationModule(model), plans, device=device, rank=0, world_size=1, time_steps=time_steps,
        autocast_dtype=None, on_chunk=collect,
    )
    return {tag: torch.cat(chunks) for tag, chunks in samples.items()}, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=Path, action="append", required=True)
    parser.add_argument("--train-tags", type=Path, required=True)
    parser.add_argument("--model-selection-tags", type=Path)
    parser.add_argument("--calibration-tags", type=Path, required=True)
    parser.add_argument("--test-tags", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--time-steps", type=int, default=32)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.time_steps <= 0 or args.folds < 2:
        parser.error("时序块必须为正，交叉验证至少两折")
    split_paths = {
        "train": args.train_tags, "calibration": args.calibration_tags, "test": args.test_tags,
    }
    if args.model_selection_tags is not None:
        split_paths["model_selection"] = args.model_selection_tags
    seen = set()
    split_details = {}
    for name, path in split_paths.items():
        tags = _read_replay_tags(path)
        if seen & tags:
            parser.error(f"{name} 划分与其他划分有重复对局")
        seen.update(tags)
        split_details[name] = {"sha256": sha256_file(path), "replays": len(tags)}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("请选择空的输出目录")

    torch.set_num_threads(4)
    configure_training_core("cpp")
    device = torch.device(args.device)
    original = resolve_v4_checkpoint(args.checkpoint)
    raw_payload = torch.load(original, map_location="cpu", weights_only=False)
    model = build_production_model_v4(
        device=device, config=model_config_from_checkpoint_payload(raw_payload),
    ).eval()
    payload = load_actor_critic_checkpoint(original, model, map_location="cpu", payload=raw_payload)
    if payload.get("training_stage") != "imitation":
        parser.error("校准只接受普通模仿训练 checkpoint")
    extra = payload.get("extra") or {}
    if extra.get("train_tags_sha256") != split_details["train"]["sha256"]:
        parser.error("训练标签与 checkpoint 不匹配")
    if extra.get("validation_tags_sha256") != split_details.get("model_selection", {}).get("sha256"):
        parser.error("选型标签与 checkpoint 不匹配")
    if model.ppo_gate_temperature != 1.0:
        parser.error("此校准使用 gate 温度 1.0，请选择符合该部署温度的 checkpoint")

    def plan(tags):
        return build_training_plan(args.index, tags, manifest_workers=4)[0]

    calibration_plans = plan(args.calibration_tags)
    test_plans = plan(args.test_tags)
    samples, _ = _evaluate(model, calibration_plans, device=device, time_steps=args.time_steps)
    selected, transform, cv = select_gate(samples, folds=args.folds)
    print(json.dumps({"event": "selected", "method": selected, "transform": asdict(transform), "cv": cv}),
          flush=True)
    # 只在参数和方法已经定下后读取盲测张量。
    blind_rows, _ = _evaluate(model, test_plans, device=device, time_steps=args.time_steps)
    blind = compare_gate(blind_rows, transform)
    apply_to_gate_head(model, transform)
    _, exported_metrics = _evaluate(model, test_plans, device=device, time_steps=args.time_steps)
    expected = blind["calibrated"]
    for name in ("decision_nll", "predicted_act_rate", "act_decision_nll"):
        predicted, measured = expected[name], exported_metrics[name]
        if predicted is None or measured is None:
            consistent = predicted is measured
        else:
            consistent = abs(predicted - measured) <= 2e-5
        if not consistent:
            raise RuntimeError(f"写入网络后的盲测指标偏离拟合结果 {name}")
    gate = {
        "method": selected, "transform": asdict(transform), "logit_temperature": 1.0,
        "source_checkpoint_sha256": sha256_file(original), "splits": split_details,
    }
    output = args.output_dir / "gate-calibrated.pt"
    improved = blind["decision_nll_delta_ci95"][1] < 0.0
    output_info = None
    if selected != "identity" and improved:
        checkpoint_id = save_actor_critic_checkpoint(
            output, model, update_step=int(payload["update_step"]), training_stage="imitation-calibrated",
            gamma_per_decision=float(payload["gamma_per_decision"]), extra={**extra, "gate_calibration": gate},
        )
        output_info = {"file": output.name, "sha256": sha256_file(output), "checkpoint_id": checkpoint_id}
    report = {
        "gate": gate, "folds": args.folds, "cross_validation": cv, "blind_test": blind,
        "baked_model_metrics": exported_metrics, "checkpoint": output_info,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "gate-calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "test", **blind, "checkpoint": output_info}), flush=True)


if __name__ == "__main__":
    main()
