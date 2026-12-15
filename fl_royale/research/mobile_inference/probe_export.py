"""展平本仓 V4 策略输入，输出可直接用于安卓推理的六项动作和两项循环状态。"""
from __future__ import annotations

import dataclasses

import torch
from torch import nn

from native_runner.training.v4.tensors import RecurrentPolicyStateV4


def reconstruct(template, leaves, offset=0):
    if isinstance(template, torch.Tensor):
        value = leaves[offset]
        return (value.bool() if template.dtype == torch.bool else value), offset + 1
    values = {}
    for field in dataclasses.fields(template):
        values[field.name], offset = reconstruct(getattr(template, field.name), leaves, offset)
    return type(template)(**values), offset


class FlatPolicy(nn.Module):
    def __init__(self, model, template):
        super().__init__()
        self.model = model
        self.template = template

    def forward(self, *inputs):
        batch, used = reconstruct(self.template, inputs)
        hidden, cell, episode_start, uniforms = inputs[used:]
        result = self.model.act_with_uniforms(
            batch, RecurrentPolicyStateV4(hidden=hidden, cell=cell),
            episode_start=episode_start.bool(), uniforms=uniforms,
        )
        action = result.actions
        return (action.gate, action.micro_action_count, action.candidate_index, action.candidate_uid,
                action.target_cell, action.delay_offset_bin, result.next_state.hidden, result.next_state.cell)
