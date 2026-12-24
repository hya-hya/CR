"""冻结老师专用的等价计算。缓存只在同一次权重加载期间有效。"""
import torch
from torch import nn


class CardTable(nn.Module):
    def __init__(self, encoder, profiles):
        super().__init__()
        cards, forms = encoder.card_form_profile_ids.shape
        ids = torch.arange(cards, device=profiles.device)
        variants = torch.arange(forms, device=profiles.device)
        x, y = torch.meshgrid(ids, variants, indexing="ij")
        self.register_buffer("table", encoder(x, y, profiles), persistent=False)

    def forward(self, card_vocab_id, runtime_form, profile_memory):
        return self.table[card_vocab_id, runtime_form]


class SpatialRows(nn.Module):
    """没有子实体且全部显式特征相同的行共享空间编码。其余行原样计算。"""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, explicit, memory, position, extent, radius, mask):
        if len(mask) <= 256:
            return self.encoder(explicit, memory, position, extent, radius, mask)
        empty = ~mask.any(1) & ~(explicit != 0).flatten(1).any(1)
        indices = (~empty).nonzero().flatten()
        n = len(indices)
        if n >= len(empty) - 1:
            return self.encoder(explicit, memory, position, extent, radius, mask)
        # 小批卷积会切换计算内核，保持至少 256 行以减小浮点误差。
        rows = torch.cat((indices, empty.long().argmax().expand(max(1, 256 - n))))
        inverse = torch.full_like(empty, n, dtype=torch.long)
        inverse[indices] = torch.arange(n, device=indices.device)
        outputs = self.encoder(*(x.index_select(0, rows) for x in
                                 (explicit, memory, position, extent, radius, mask)))
        return tuple(x.index_select(0, inverse) for x in outputs)


@torch.inference_mode()
def prepare(teacher):
    if teacher.training or teacher.config.lane_encoder:
        raise ValueError("需要已切换至评估模式的原版 V4 老师")
    teacher.requires_grad_(False)
    effects = teacher.effect_encoder.all_effects()
    profiles = teacher.mechanic_profile_encoder(effects)
    teacher.frozen_effect_memory = effects
    teacher.frozen_profile_memory = profiles
    original = teacher.card_encoder
    table = CardTable(original, profiles)
    for module in list(teacher.modules()):
        if getattr(module, "card_encoder", None) is original:
            module.card_encoder = table
    teacher.spatial_encoder = SpatialRows(teacher.spatial_encoder)
    teacher.relation_transformer.share_edge_indices = True
    return teacher


@torch.inference_mode()
def decide(teacher, batch, state, first):
    """两侧全量递归，只对老师选择出手的行执行后续条件采样。"""
    from dataclasses import fields
    from .decoding import ShadowCandidateLegality
    from .model import _distribution
    from .tensors import ActionSequenceV4, GATE_ACT

    context = teacher.forward(batch, state, episode_start=first, validate=False)
    legal = ShadowCandidateLegality.initial_mask(batch.candidates).any(dim=1)
    mask = torch.stack((torch.ones_like(legal), legal), 1)
    sample = teacher.ppo_rollout_sampling
    distribution = _distribution(teacher.gate_head(context.policy_context), mask=mask, validate=False,
                                 temperature=teacher.ppo_gate_temperature if sample else 1.)
    gate = teacher._choice(distribution, sample=sample)
    selected = (gate == GATE_ACT).nonzero().flatten()
    shape = (len(gate), teacher.config.max_micro_actions)
    sequence = ActionSequenceV4(gate, torch.zeros_like(gate), *(gate.new_full(shape, -1) for _ in range(4)))
    if selected.numel():
        chosen = teacher.decode_teacher_actions(batch, context, selected)
        for field in fields(sequence):
            getattr(sequence, field.name).index_copy_(0, selected, getattr(chosen, field.name))
    return sequence, context.next_state
