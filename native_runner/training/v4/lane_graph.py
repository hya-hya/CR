"""固定形状的速猪模仿学习。只把无状态的计算录入图，变长 LSTM 保留真实的时间和批量。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from . import training_core
from .forecast import anticipation_loss
from .opponent import OpponentTargets, opponent_losses
from .imitation import ILLossWeightsV4, _prior_adjusted_gate_log_prob
from .lane_batches import BUCKETS, FIXED_ROWS, FIXED_WIDTHS, LaneBatch, _pad
from .model import REMAINING_TIME, _safe_categorical_mask
from .tensors import RecurrentPolicyStateV4


class Features(NamedTuple):
    scene_state: Tensor
    spatial_summary: Tensor
    scalar_summary: Tensor
    event_summary: Tensor
    previous_action_summary: Tensor
    candidate_summary: Tensor
    public_enemy_tokens: Tensor
    token_memory: Tensor
    candidate_memory: Tensor


class DecoderInputs(NamedTuple):
    token_memory: Tensor
    token_mask: Tensor
    candidate_memory: Tensor


def encode(module, x):
    """用共享权重编码稀疏批次，池化前恢复原槽位。"""
    return Features(*training_core.training_ops.lane_encode(
        x, dict(module.named_parameters()), module.catalog, FIXED_WIDTHS, module.cfg.effect_dim, module.cfg.child_dim
    ))


def _log_probs(logits, mask):
    return F.log_softmax(logits.float().masked_fill(~_safe_categorical_mask(mask), -torch.inf), -1)


def _selected(log_probs, index):
    return log_probs.gather(1, index[:, None]).squeeze(1)


def objective(policy, x, features, hidden, args):
    """WAIT 只训练出牌门、价值和预判。单动作 ACT 仍计算出牌后的剩余合法候选与停止概率。"""
    context = policy._policy_context(features, hidden, torch.zeros_like(hidden))
    state = context.policy_context
    gate, allowed = x["gate"], x["gate_allowed"]
    gate_mask = torch.stack((torch.ones_like(allowed), allowed), 1)
    lp = _selected(_log_probs(policy.gate_head(state), gate_mask), gate)
    if args.gate_prior_correction:
        lp = _prior_adjusted_gate_log_prob(lp, gate, args.gate_act_weight)

    act = x["act"]
    policy_state = state.index_select(0, act)
    mask = torch.cat((x["tower_mask"], x["cards_mask"], x["group_mask"]), 1).index_select(0, act)
    tokens = torch.cat((features.scene_state.index_select(0, act)[:, None], features.token_memory), 1)
    decoder = DecoderInputs(tokens, torch.cat((torch.ones_like(mask[:, :1]), mask), 1), features.candidate_memory)
    cards = policy.response_encoder(policy_state, decoder)
    base = policy._decoder_context(policy.decoder_initial(policy_state), decoder.token_memory, decoder.token_mask)
    idx, cell, delay = x["index"], x["target"], x["delay"]
    candidate_lp = _selected(_log_probs(policy.candidate_logits(base, cards), x["legal"]), idx)
    selected = policy._selected_candidate_memory(cards, idx)
    spatial = policy.placement_encoder.place(
        torch.cat((features.token_memory[:, : FIXED_WIDTHS[0]], features.token_memory[:, FIXED_ROWS:]), 1),
        torch.cat((mask[:, : FIXED_WIDTHS[0]], mask[:, FIXED_ROWS:]), 1),
        x["xy"],
        x["planes"].float(),
    )
    logits, keys = policy._location_logits(base, selected, spatial, channels_last=True)
    location_lp = _selected(_log_probs(logits.flatten(1), x["placement"]), cell.clamp_min(0))
    chosen = keys.flatten(2).transpose(1, 2)[torch.arange(len(cell), device=cell.device), cell.clamp_min(0)]
    target = torch.where((cell >= 0)[:, None], chosen, policy.no_target_embedding[None])
    delay_lp = F.log_softmax(
        policy._delay_offset_logits(
            base, selected, target, x["scalar"][:, REMAINING_TIME].index_select(0, act)
        ).float(),
        -1,
    )
    action = policy._action_embedding(selected, target, delay)
    remaining = x["remaining"]
    summary = policy.lane_encoder.pool(cards, remaining)
    ar = torch.cat((action, x["shadow"], summary), -1)
    stop_logits = policy.continue_head(torch.cat((base, ar), -1))
    stop_mask = torch.stack((torch.ones_like(remaining[:, 0]), remaining.any(1)), 1)
    stop_lp = _log_probs(stop_logits, stop_mask)[:, 0] + policy.decoder_step(ar).sum(-1) * 0.0

    stats = training_core.training_ops.lane_stats(
        lp, candidate_lp, location_lp, delay_lp, stop_lp, context.value, x["returns"], x["value_loss_mask"],
        x["gate_loss_mask"], act, x["act_mask"], cell, delay, gate, args.delay_neighbor_weight, args.gate_act_weight,
    )
    aux = anticipation_loss(policy.anticipation_head(state), x["labels"])
    weights = ILLossWeightsV4.for_timing(getattr(args, "timing_weight", 1.0))
    loss = stats[0].sum() + args.anticipation_weight * aux
    # 保持原始分头统计，权重只影响反向传播。
    if weights.gate != 1.0:
        loss = loss + (weights.gate - 1) * stats[0, 0] + (weights.delay - 1) * stats[0, 3]
    if policy.config.opponent_prediction:
        targets = OpponentTargets(*(x["opponent_" + key] for key in OpponentTargets._fields))
        logits = policy.opponent_head(
            state, features.public_enemy_tokens, x["cards_card_vocab_id"][:, FIXED_WIDTHS[1]:],
            x["cards_mask"][:, FIXED_WIDTHS[1]:],
        )
        losses = opponent_losses(logits, targets)
        loss = loss + args.opponent_weight * losses.mean()
        aux = torch.cat((aux.view(1), losses))
    return loss, stats.detach(), aux.detach()


class StepGraph:
    """图之间只传数值和梯度。循环层在图外按真实 [时间, 轨迹] 递推，补齐行不进入状态。"""

    def __init__(self, policy, batch, args):
        self.policy = policy
        self.data = batch.data.to(device=next(policy.parameters()).device, copy=True)
        self.layout = batch.layout
        static = replace(batch, data=self.data)
        self.starts = static.views()["episode_start"]
        self.forward = torch.cuda.CUDAGraph()
        self.head = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.hidden = torch.zeros(
            batch.capacity.frames, policy.config.lstm_hidden_dim, device=self.data.device, requires_grad=True
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(2):

                def capture(graph, recording=i):
                    return torch.cuda.graph(graph, stream=stream) if recording else nullcontext()

                policy.zero_grad(set_to_none=True)
                self.hidden.grad = None
                with capture(self.forward), torch.autocast("cuda", dtype=torch.bfloat16):
                    for_inputs = static.inputs()
                    features = encode(policy.lane_encoder, for_inputs)
                    self.core = policy._core_input(features)
                # 仅有循环层输入使用上一动作汇总。其余旁路也要在反传时累加。
                detached = Features(*(v.detach().requires_grad_(True) for v in features))
                with capture(self.head):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        self.loss, self.stats, self.aux = objective(policy, for_inputs, detached, self.hidden, args)
                    self.loss.backward()
                self.core_grad = torch.zeros_like(self.core)
                with capture(self.backward):
                    paths = [(v, d.grad) for v, d in zip(features, detached) if d.grad is not None]
                    torch.autograd.backward(
                        [self.core, *(v for v, g in paths)], [self.core_grad, *(g for v, g in paths)]
                    )
                self.gradients = [(p, p.grad) for p in policy.parameters() if p.grad is not None]
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, batch: LaneBatch, state: RecurrentPolicyStateV4):
        if batch.layout != self.layout:
            raise ValueError("训练图输入布局发生变化")
        self.data.copy_(batch.data, non_blocking=True)
        self.forward.replay()
        steps, lanes = batch.time_steps, batch.batch_size
        n = steps * lanes
        inputs = self.core.detach()[:n].view(steps, lanes, -1).requires_grad_(True)
        # 此处 BF16 会在部分 PyTorch 版本退回逐拍实现。FP32 让 cuDNN 融合整段并保留跨块状态精度。
        hidden, h, c = training_core.training_ops.recurrent_sequence(
            inputs.float(),
            state.hidden,
            state.cell,
            self.starts[:lanes],
            self.policy.lstm_core.sequence_weights(),
            True,
        )
        self.hidden.detach()[:n].copy_(hidden.detach().flatten(0, 1))
        self.hidden.detach()[n:].zero_()
        self.head.replay()
        hidden.backward(self.hidden.grad[:n].view_as(hidden))
        self.core_grad[:n].copy_(inputs.grad.flatten(0, 1))
        # 同一个桶可先跑长时间窗再跑短窗。反向图覆盖整个桶，尾部不能带入上一批的梯度。
        self.core_grad[n:].zero_()
        self.backward.replay()
        for p, grad in self.gradients:
            p.grad = grad
        return RecurrentPolicyStateV4(h[0].detach(), c[0].detach()), self.loss.detach(), self.stats, self.aux


def _eager_step(policy, batch, state, args):
    """超出预设桶时按实际大小执行同样的目标，避免为罕见形状长期占用显存。"""
    batch = replace(batch, data=batch.data.to(state.hidden.device))
    x = batch.inputs()
    steps, lanes = batch.time_steps, batch.batch_size
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = encode(policy.lane_encoder, x)
        core = policy._core_input(features)[: steps * lanes].view(steps, lanes, -1)
    hidden, h, c = training_core.training_ops.recurrent_sequence(
        core.float(), state.hidden, state.cell, x["episode_start"][:lanes], policy.lstm_core.sequence_weights(), True
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, stats, aux = objective(policy, x, features, _pad(hidden.flatten(0, 1), batch.capacity.frames), args)
    loss.backward()
    return RecurrentPolicyStateV4(h[0].detach(), c[0].detach()), loss.detach(), stats, aux


def lane_step(graphs, policy, batch, state, args):
    cap = batch.capacity
    if cap not in BUCKETS or (cap in graphs and graphs[cap].layout != batch.layout):
        return _eager_step(policy, batch, state, args)
    if cap not in graphs:
        graphs[cap] = StepGraph(policy, batch, args)
        policy.zero_grad(set_to_none=True)
    return graphs[cap].run(batch, state)
