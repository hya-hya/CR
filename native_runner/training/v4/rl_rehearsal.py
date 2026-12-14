"""从源检查点绑定的模仿学习训练划分提取复习样本。"""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor

from . import training_core
from .cache import load_il_cache_index, load_il_cache_shards
from .decoding import ShadowCandidateLegality
from .policy_session import sha256_file
from .tensors import RecurrentPolicyStateV4
from .train_imitation_cache import (
    _chunk_ranges, _epoch_groups, _read_replay_tags, _training_chunks, build_training_plan,
)


@dataclass
class Rehearsal:
    gate_input: Tensor
    gates: Tensor
    value_input: Tensor
    returns: Tensor
    summary: dict


def rehearsal_plans(extra, count):
    if count < 1 or extra.get("world_size") != 1 or extra.get("shards_per_rank") != 1:
        raise ValueError("复习要求单卡单分片训练检查点及正分片数")
    train = Path(extra["train_tags_path"])
    validation = Path(extra["validation_tags_path"])
    if sha256_file(train) != extra["train_tags_sha256"] or sha256_file(validation) != extra["validation_tags_sha256"]:
        raise ValueError("源检查点绑定的划分已变化")
    if _read_replay_tags(train) & _read_replay_tags(validation):
        raise ValueError("复习样本与源验证集重叠")
    indexes = tuple(Path(path) for path in extra["cache_indexes"])
    for path in indexes:
        if sha256_file(path) != extra["cache_index_sha256"][str(path)]:
            raise ValueError("复习索引已变化")
        for entry in load_il_cache_index(path)["shards"]:
            expected = dict(entry)
            name = expected.pop("summary_file")
            if Path(name).name != name or json.loads((path.parent / name).read_text()) != expected:
                raise ValueError("复习分片摘要与源索引不一致")
    plans, metadata = build_training_plan(indexes, train, manifest_workers=4)
    for key in ("train_tags_sha256", "cache_index_sha256", "selected_replays", "selected_owner_frames"):
        if metadata[key] != extra[key]:
            raise ValueError(f"复习缓存或样本数变化 {key}")
    epoch = max(0, extra["next_epoch"] - 1)
    groups = _epoch_groups(plans, seed=extra["seed"], epoch=epoch, group_size=1)[:extra["max_groups"]]
    if extra["next_epoch"] == 0:
        groups = groups[:extra["next_group"]]
    if len(groups) < count:
        raise ValueError("检查点已经训练过的分片数不足")
    return [group[0] for group in groups[:count]]


@torch.no_grad()
def extract_rehearsal(loaded, device, count, batch_steps):
    if loaded.training_stage != "imitation" or training_core.training_ops is None:
        raise ValueError("复习需要原始模仿学习权重和 C++ 训练核心")
    checkpoint = torch.load(loaded.checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["checkpoint_id"] != loaded.checkpoint_id or sha256_file(loaded.checkpoint_path) != loaded.checkpoint_sha256:
        raise ValueError("复习期间源检查点已变化")
    extra = checkpoint["extra"]
    del checkpoint
    plans = rehearsal_plans(extra, count)
    model = loaded.model
    gate_inputs, gates, value_inputs, returns = [], [], [], []
    for plan in plans:
        shards = load_il_cache_shards((plan.summary_path,))
        state = model.initial_state(len(plan.sequence_indices), device=device)
        ranges = _chunk_ranges((plan,), batch_steps)
        for seq, _, keep in _training_chunks(shards, (plan,), ranges, device, compact=True,
                                              steps=batch_steps, dummy=False, loader=None):
            if keep is not None:
                state = state.index_select(torch.tensor(keep, device=device))
            batch = seq.observations.flat
            encoded = model.encode_observation(batch, validate=True)
            core = model.lstm_core
            hidden, h, c = training_core.training_ops.recurrent_cells(
                model._core_input(encoded).reshape(seq.time_steps, seq.batch_size, -1),
                state.hidden, state.cell, seq.episode_start,
                core.weight_ih, core.weight_hh, core.bias_ih, core.bias_hh,
            )
            state = RecurrentPolicyStateV4(h, c)
            hidden = hidden.flatten(0, 1)
            context = model._policy_context(encoded, hidden, torch.zeros_like(hidden))
            if seq.gate_loss_mask is None or seq.value_loss_mask is None:
                raise ValueError("复习分片缺少可信监督掩码")
            legal = ShadowCandidateLegality(batch.candidates, model.config).candidate_mask().any(-1)
            gate_mask = (seq.valid_mask & seq.gate_loss_mask).flatten() & legal
            value_mask = (seq.valid_mask & seq.value_loss_mask).flatten()
            gate_inputs.append(model.gate_head[:-1](context.policy_context[gate_mask]))
            gates.append(seq.action_tensor("gate").flatten()[gate_mask])
            value_inputs.append(context.value_context[value_mask])
            returns.append(seq.returns.flatten()[value_mask])
        del shards
    labels, rewards = torch.cat(gates), torch.cat(returns)
    if not labels.numel() or not rewards.numel() or not bool(torch.isfinite(rewards).all()):
        raise ValueError("复习样本无效")
    summary = {
        "train_tags_sha256": extra["train_tags_sha256"],
        "shards": {str(plan.summary_path): sha256_file(plan.summary_path) for plan in plans},
        "matches": sum(plan.replay_count for plan in plans),
        "gate_frames": len(labels), "value_frames": len(rewards),
    }
    return Rehearsal(torch.cat(gate_inputs), labels, torch.cat(value_inputs), rewards, summary)
