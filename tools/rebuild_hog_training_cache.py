"""用本地原始对局和现有观测，按命令下发拍重新生成可信的速猪训练标签。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import torch

from native_runner.contracts import ActionKind
from native_runner.crx_engine.re.hog_il_produce import (
    DATASET, EXPERT_TIMING, HogLaneResult, _flip_action, _swap_episode, issue_timed_actions, write_hog_shard,
)
from native_runner.match_factory import NATIVE_GAMEPLAY_END_TICK
from native_runner.royaleapi_replay import RoyaleAPIReplayError, prepare_collected_replay
from native_runner.training.v4.cache import load_il_cache_index, load_il_cache_shard, write_il_cache_index
from native_runner.training.v4.expert import (
    FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS, ExpertActionAlignmentError,
    build_expert_action_batch, group_expert_action_windows, replay_expert_actions,
)
from native_runner.training.v4.factory import build_episode_tensorizer_v4
from native_runner.training.v4.tensors import CANDIDATE_DEPLOY, GATE_ACT


class _CacheClockMismatch(ValueError):
    pass


def _cached_ticks(sequence) -> torch.Tensor:
    ticks = torch.arange(sequence.time_steps) * POLICY_DECISION_TICKS + FIRST_POLICY_DECISION_TICK
    clock = torch.cat([item.match_scalars[:, 0] for item in sequence.observations])
    expected = ((NATIVE_GAMEPLAY_END_TICK - ticks).clamp_min(0) / NATIVE_GAMEPLAY_END_TICK).to(clock.dtype)
    if not sequence.natural_time or not bool(sequence.episode_start[0, 0]) or bool(sequence.episode_start[1:].any()):
        raise _CacheClockMismatch("缓存序列缺少唯一的自然时间起点")
    if not torch.equal(clock, expected):
        raise _CacheClockMismatch("缓存时钟与原定五拍采样格不一致")
    return ticks


def _verified_debit(cost: float, before: float, after: float) -> bool:
    # 五拍最多约恢复 0.27 圣水，额外余量用于缓存的 FP16 舍入。
    return cost > 0.0 and cost - 0.40 <= before - after <= cost + 0.06


def _rebuild_sequence(sequence, prepared, owner: int):
    ticks = _cached_ticks(sequence)
    source_actions = tuple(item for item in replay_expert_actions(prepared.replay) if item.owner == owner)
    windows = group_expert_action_windows(tuple(
        item for item in issue_timed_actions(source_actions) if item.source_tick >= FIRST_POLICY_DECISION_TICK
    ))
    episode = prepared.replay.episode_config
    tensorizer = build_episode_tensorizer_v4(episode if owner == 0 else _swap_episode(episode), actor_owner=0)
    perspective = tensorizer.perspective
    gate_mask = (sequence.gate_loss_mask if sequence.gate_loss_mask is not None else sequence.valid_mask).clone()
    original_gate = torch.stack([action.gate for action in sequence.actions])
    original_actions = int(((original_gate == GATE_ACT) & gate_mask).sum())
    counters = defaultdict(int, source_actions=len(source_actions), cached_act_frames=original_actions)
    mana = torch.cat([item.match_scalars[:, 4] for item in sequence.observations]).float() * 10.0
    wait = build_expert_action_batch(
        sequence.observations[0], ((),), decision_ticks_by_row=(int(ticks[0]),),
        perspectives=(perspective,), config=tensorizer.config,
    )
    empty_previous = tensorizer._empty_previous_action().to_storage()
    previous = empty_previous
    observations, actions = [], []
    for row, (tick, batch) in enumerate(zip(ticks.tolist(), sequence.observations, strict=True)):
        observations.append(replace(batch, previous_action=previous))
        previous = empty_previous
        action = wait
        window = windows.get((tick, owner), ())
        if window:
            # 已知有专家命令但无法核验的行不能当成 WAIT 监督。
            gate_mask[row, 0] = False
            if (row + 1 >= sequence.time_steps or tick + POLICY_DECISION_TICKS >= NATIVE_GAMEPLAY_END_TICK
                    or not bool(sequence.valid_mask[row:row + 2, 0].all())):
                counters["outside_verified_prefix"] += 1
            elif len(window) != 1 or window[0].action.kind is not ActionKind.PLAY_CARD:
                counters["ambiguous_debit"] += 1
            else:
                timed = window[0]
                candidates = batch.candidates
                matches = (
                    candidates.mask[0] & (candidates.variant[0] == CANDIDATE_DEPLOY)
                    & (candidates.native_visible_card_id[0] == timed.action.card_id)
                ).nonzero(as_tuple=True)[0]
                if matches.numel() != 1:
                    counters["missing_candidate"] += 1
                else:
                    candidate = int(matches[0])
                    cost = float(candidates.cost[0, candidate])
                    if not _verified_debit(cost, float(mana[row]), float(mana[row + 1])):
                        counters["unverified_debit"] += 1
                    else:
                        expert = replace(timed.action, hand_slot=int(candidates.native_hand_slot[0, candidate]))
                        if owner == 1:
                            # 现有观测已归一化到 actor0，源动作使用相同的 180° 变换。
                            expert = _flip_action(expert)
                        try:
                            action = build_expert_action_batch(
                                batch, ((replace(timed, action=expert),),), decision_ticks_by_row=(tick,),
                                perspectives=(perspective,), config=tensorizer.config,
                            )
                        except ExpertActionAlignmentError:
                            counters["illegal_action"] += 1
                        else:
                            gate_mask[row, 0] = True
                            counters["rebuilt_act_frames"] += 1
                            counters["unchanged_act_frames"] += int(
                                bool(original_gate[row, 0] == GATE_ACT)
                                and torch.equal(sequence.actions[row].candidate_uid, action.candidate_uid)
                            )
                            tensorizer.record_action(action, batch, validate=False)
                            previous = tensorizer._previous_action.to_storage()
        actions.append(action)
    return replace(sequence, observations=tuple(observations), actions=tuple(actions), gate_loss_mask=gate_mask), counters


def _source_payloads(dataset: Path, scan: dict[str, int], tags: set[str]) -> dict[str, str]:
    import pyarrow.parquet as pq

    by_part = defaultdict(list)
    for tag in sorted(tags):
        by_part[scan[tag]].append(tag)
    payloads = {}
    for part, requested in by_part.items():
        table = pq.read_table(
            dataset / "replays" / f"part-{part:06d}.parquet", columns=["replay_tag", "payload_json"],
            filters=[("replay_tag", "in", requested)],
        )
        for row in table.to_pylist():
            tag = row["replay_tag"]
            if tag in payloads:
                raise ValueError(f"回放 {tag} 在源数据中重复")
            payloads[tag] = row["payload_json"]
    if set(payloads) != tags:
        raise ValueError(f"源数据缺少 {len(tags - set(payloads))} 个回放")
    return payloads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--scan", type=Path, default=Path("artifacts/K/scan"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="+", required=True, help="源 index 中的 0 基分片编号")
    parser.add_argument("--validation-shards", type=int, nargs="*", default=[])
    parser.add_argument("--test-shards", type=int, nargs="*", default=[])
    args = parser.parse_args()
    index = load_il_cache_index(args.index)
    validation, test = set(args.validation_shards), set(args.test_shards)
    if len(args.shards) != len(set(args.shards)) or any(not 0 <= i < len(index["shards"]) for i in args.shards):
        parser.error("分片编号重复或越界")
    if validation & test or not (validation | test) <= set(args.shards):
        parser.error("验证与测试分片须互斥，并从指定分片中选出")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("请指定新的输出目录")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    scan = {}
    for path in args.scan.glob("part-*.jsonl"):
        part = int(path.stem.split("-")[-1])
        with path.open(encoding="utf-8") as source:
            for line in source:
                scan[json.loads(line)["replay_tag"]] = part
    contract = {
        **index["contract"],
        "expert_timing": EXPERT_TIMING,
        "action_receipt": "single-deploy-elixir-debit-v1",
        "parent_index_sha256": index["index_sha256"],
    }
    summaries, audit = [], []
    splits = {"train": set(), "validation": set(), "test": set()}
    seen = {}
    for i in args.shards:
        source = index["shards"][i]
        shard = load_il_cache_shard(args.index.parent / source["summary_file"])
        results, by_owner = [], {"0": defaultdict(int), "1": defaultdict(int)}
        metadata = {item["replay_tag"]: item for item in shard.manifest["results"]}
        payloads = _source_payloads(args.dataset, scan, {item.replay_tag for item in shard.descriptors})
        split = "validation" if i in validation else "test" if i in test else "train"
        for sequence_index, descriptor in enumerate(shard.descriptors):
            tag = descriptor.replay_tag
            if seen.setdefault(tag, split) != split:
                raise ValueError(f"回放 {tag} 跨数据集划分")
            baseline = metadata[tag]
            try:
                prepared = prepare_collected_replay(json.loads(payloads[tag]))
                rebuilt, counts = _rebuild_sequence(shard.sequence(sequence_index), prepared, descriptor.owner)
            except (RoyaleAPIReplayError, _CacheClockMismatch) as error:
                by_owner[str(descriptor.owner)]["skipped_replays"] += 1
                print(json.dumps({"skipped_replay": tag, "reason": str(error)}, ensure_ascii=False), flush=True)
                continue
            splits[split].add(tag)
            for key, count in counts.items():
                by_owner[str(descriptor.owner)][key] += count
            results.append(HogLaneResult(
                replay_tag=tag, owner=descriptor.owner, sequence=rebuilt, completed=baseline["completed"],
                failure_reason=baseline["failure_reason"], first_untrusted_tick=baseline["first_untrusted_tick"],
                simulated_end_tick=baseline["simulated_end_tick"], source_end_tick=baseline["source_end_tick"],
                expert_action_count=counts["source_actions"], executed_expert_action_count=counts["rebuilt_act_frames"],
                winner_matches=baseline["winner_matches"], crowns_match=baseline["crowns_match"],
                decision_frame_count=descriptor.length,
            ))
        if results:
            shard_id = f"hog-shard-{i:06d}"
            summaries.append(write_hog_shard(args.out / f"{shard_id}.cril.zst", results, shard_id=shard_id, contract=contract))
        result = {"shard": i, "split": split, "replays": len(results), "by_owner": by_owner}
        audit.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del shard, results
    write_il_cache_index(args.out / "index.json", summaries, contract=contract)
    for name, tags in splits.items():
        (args.out / f"{name}_tags.txt").write_text("".join(tag + "\n" for tag in sorted(tags)), encoding="utf-8")
    (args.out / "rebuild-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
