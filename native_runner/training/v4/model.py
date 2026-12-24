"""Universal-card relation/spatial recurrent actor-critic, version 4."""

from __future__ import annotations

from dataclasses import fields
import math

import torch
from torch import Tensor, nn
from torch.distributions import Categorical
import torch.nn.functional as F

from ...match_factory import NATIVE_GAMEPLAY_END_TICK
from . import training_core
from .catalog import AbilityCatalogV1, CardCatalogV1, EntityArchetypeCatalogV1
from .components import (
    ActiveEffectEncoder,
    BattleGroupEncoder,
    CandidateEncoder,
    CardTokenEncoder,
    EventSetEncoder,
    EffectSemanticEncoder,
    GenericScalarEncoder,
    GlobalCardEncoder,
    LocalChildSetEncoder,
    MechanicProfileEncoder,
    PreviousActionEncoder,
    RelationTransformerV4,
    SpatialScatterEncoder,
    TowerEncoder,
    assemble_global_tokens,
    gather_memory,
    masked_logits,
    mlp,
)
from .forecast import HORIZONS
from .opponent import OpponentHead
from .lane_encoder import LaneEncoder, PlacementEncoder, ResponseEncoder
from .mechanics import EffectSemanticCatalogV1, MechanicProfileCatalogV1
from .config import (
    CARD_STATIC_FEATURE_NAMES, MATCH_SCALAR_NAMES, ModelConfigV4, UNIVERSAL_ACTION_VERSION, UNIVERSAL_OBSERVATION_VERSION,
    UNIVERSAL_POLICY_VERSION,
)
from .decoding import ShadowCandidateLegality
from .tensors import (
    ActionEvaluationComponentsV4,
    ActionSequenceV4,
    CardSetV4,
    EncodedObservationV4,
    GATE_ACT,
    GateDiagV4,
    PolicyContextV4,
    PolicyOutputV4,
    RecurrentPolicyStateV4,
    TARGET_GRID,
    UniversalSemanticBatchV4,
)


REMAINING_TIME = MATCH_SCALAR_NAMES.index("remaining_time_over_300000ms")
POLICY_VERSION_V4 = UNIVERSAL_POLICY_VERSION
OBSERVATION_VERSION_V4 = UNIVERSAL_OBSERVATION_VERSION
ACTION_VERSION_V4 = UNIVERSAL_ACTION_VERSION


def _safe_categorical_mask(mask: Tensor) -> Tensor:
    """Add a never-observed fallback to otherwise empty categorical rows."""

    if mask.shape[-1] <= 0:
        raise ValueError("categorical vocabulary cannot be empty")
    empty = ~mask.any(dim=-1, keepdim=True)
    return torch.cat((mask[..., :1] | empty, mask[..., 1:]), dim=-1)


def _distribution(
    logits: Tensor,
    *,
    mask: Tensor | None,
    temperature: float,
    validate: bool,
    mix: float = 0.0,
    mix_temperature: float = 1.0,
) -> Categorical:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("categorical temperature must be finite and positive")
    scaled = logits / float(temperature)
    if mask is not None:
        scaled = masked_logits(scaled, _safe_categorical_mask(mask), validate=validate)
    if mix and mix > 0.0:
        # daybreak learner_mix：行为/打分策略 = (1-mix)·π(T) + mix·π(mix_temperature)
        # 的概率插值。Cat(probs=插值) 让 sample/log_prob/entropy 全天然等于
        # 精确混合分布——行为 logprob 与 PPO 新策略 logprob 同构免特判。
        if not math.isfinite(mix) or not 0.0 < mix < 1.0:
            raise ValueError("categorical mix must be in (0,1)")
        if not math.isfinite(mix_temperature) or mix_temperature <= 0.0:
            raise ValueError("categorical mix_temperature must be finite and positive")
        alt = logits / float(mix_temperature)
        if mask is not None:
            alt = masked_logits(alt, _safe_categorical_mask(mask), validate=validate)
        # 两个分量 Categorical 也必须透传 validate_args——缺省走 torch
        # 全局校验（_is_all_true → 设备同步），在 CUDA Graph capture
        # 域内非法；外层本来就是这么写的。
        probs = (1.0 - float(mix)) * Categorical(logits=scaled, validate_args=validate).probs \
            + float(mix) * Categorical(logits=alt, validate_args=validate).probs
        return Categorical(probs=probs, validate_args=validate)
    return Categorical(logits=scaled, validate_args=validate)


def _reduce_log_prob_components_v4(components: ActionEvaluationComponentsV4) -> Tensor:
    return torch.stack(
        (
            components.gate_log_prob,
            components.candidate_log_prob.sum(dim=-1),
            components.target_log_prob.sum(dim=-1),
            components.delay_offset_log_prob.sum(dim=-1),
            components.continue_log_prob,
        ),
        dim=-1,
    )


class _SequenceLSTMCell(nn.LSTMCell):
    """单步和融合序列共用一组参数，保留原有 LSTMCell 检查点字段。"""

    def sequence_weights(self) -> tuple[Tensor, ...]:
        return self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if not self.weight_ih.is_cuda or not torch.backends.cudnn.enabled:
            return self

        # 与 nn.LSTM.flatten_parameters 使用同一布局。仅在迁移设备或转换精度时
        # 整理，避免融合序列每次调用都产生副本，也不在前向期间改写参数地址。
        weights = self.sequence_weights()
        if not all(w.dtype == self.weight_ih.dtype and torch.backends.cudnn.is_acceptable(w) for w in weights):
            return self
        if len({w.untyped_storage().data_ptr() for w in weights}) != len(weights):
            return self
        if torch._use_cudnn_rnn_flatten_weight():
            from torch.backends.cudnn.rnn import get_cudnn_mode

            with torch.cuda.device_of(self.weight_ih), torch.no_grad():
                torch._cudnn_rnn_flatten_weight(
                    weights, len(weights), self.input_size, get_cudnn_mode("LSTM"),
                    self.hidden_size, 0, 1, False, False,
                )
        return self


class UniversalCardPolicyV4(nn.Module):
    """Global-card policy with one LSTM and candidate-pointer actions."""

    def __init__(
        self,
        catalog: CardCatalogV1,
        *,
        ability_catalog: AbilityCatalogV1,
        entity_archetype_catalog: EntityArchetypeCatalogV1,
        effect_catalog: EffectSemanticCatalogV1,
        mechanic_profile_catalog: MechanicProfileCatalogV1,
        config: ModelConfigV4 | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfigV4()
        self.catalog = catalog
        self.ability_catalog = ability_catalog
        self.entity_archetype_catalog = entity_archetype_catalog
        self.effect_catalog = effect_catalog
        self.mechanic_profile_catalog = mechanic_profile_catalog
        config = self.config
        if ability_catalog.card_scope != catalog.raw_card_ids:
            raise ValueError("AbilityCatalog and CardCatalog scopes differ")
        if entity_archetype_catalog.card_scope != catalog.raw_card_ids:
            raise ValueError("EntityArchetypeCatalog and CardCatalog scopes differ")
        if effect_catalog.card_scope != catalog.raw_card_ids:
            raise ValueError("EffectSemanticCatalog and CardCatalog scopes differ")
        if mechanic_profile_catalog.card_scope != catalog.raw_card_ids:
            raise ValueError("MechanicProfileCatalog and CardCatalog scopes differ")
        if len(mechanic_profile_catalog.card_form_profile_ids) != catalog.vocab_size:
            raise ValueError("MechanicProfileCatalog card mapping has the wrong size")
        if len(mechanic_profile_catalog.ability_profile_ids) != ability_catalog.vocab_size:
            raise ValueError("MechanicProfileCatalog Ability mapping has the wrong size")
        if len(mechanic_profile_catalog.archetype_profile_ids) != entity_archetype_catalog.vocab_size:
            raise ValueError("MechanicProfileCatalog archetype mapping has the wrong size")
        if len(mechanic_profile_catalog.tower_troop_profile_ids) != config.tower_troop_type_count:
            raise ValueError("MechanicProfileCatalog Tower Troop mapping is invalid")
        if any(
            operation.effect_vocab_id >= effect_catalog.vocab_size
            or operation.produced_archetype_id >= entity_archetype_catalog.vocab_size
            for operations in mechanic_profile_catalog.profile_operations
            for operation in operations
        ):
            raise ValueError("MechanicProfileCatalog references an out-of-scope identity")
        if ability_catalog.vocab_size > config.ability_vocab_size:
            raise ValueError("AbilityCatalog exceeds ModelConfigV4 capacity")
        if entity_archetype_catalog.vocab_size > config.child_archetype_count:
            raise ValueError("EntityArchetypeCatalog exceeds ModelConfigV4 capacity")

        if config.lane_encoder:
            self.lane_encoder = LaneEncoder(config, catalog, effect_catalog.vocab_size)
            self.placement_encoder = PlacementEncoder(config)
        else:
            self.effect_encoder = EffectSemanticEncoder(config, effect_catalog)
            self.mechanic_profile_encoder = MechanicProfileEncoder(config, mechanic_profile_catalog)
            self.active_effect_encoder = ActiveEffectEncoder(config)
            self.card_encoder = GlobalCardEncoder(config, catalog, mechanic_profile_catalog)
            self.child_encoder = LocalChildSetEncoder(config, self.card_encoder, mechanic_profile_catalog)
            self.group_encoder = BattleGroupEncoder(config, self.card_encoder)
            self.tower_encoder = TowerEncoder(config, mechanic_profile_catalog)
            self.card_token_encoder = CardTokenEncoder(config, self.card_encoder)
            self.relation_transformer = RelationTransformerV4(config)
            self.spatial_encoder = SpatialScatterEncoder(config)
            self.scalar_encoder = GenericScalarEncoder(config)
            self.event_encoder = EventSetEncoder(config, self.card_encoder)
            self.previous_action_encoder = PreviousActionEncoder(config, self.card_encoder, mechanic_profile_catalog)
            self.candidate_encoder = CandidateEncoder(
                config,
                self.card_encoder,
                ability_features=ability_catalog.feature_tensor(config),
                mechanic_catalog=mechanic_profile_catalog,
            )

        core_input_width = (
            config.token_dim
            + config.spatial_summary_dim
            + config.scalar_summary_dim
            + config.event_summary_dim
            + config.previous_action_dim
            + config.candidate_summary_dim
        )
        if not config.lane_encoder and core_input_width != 896:
            raise ValueError("V4 core concatenation must have width 896")
        self.input_projection = mlp(core_input_width, config.lstm_input_dim)
        self.lstm_core = _SequenceLSTMCell(config.lstm_input_dim, config.lstm_hidden_dim)
        self.core_output_norm = nn.LayerNorm(config.lstm_hidden_dim)

        self.scene_policy_skip = nn.Linear(config.token_dim, config.lstm_hidden_dim)
        self.spatial_policy_skip = nn.Linear(config.spatial_summary_dim, config.lstm_hidden_dim)
        self.candidate_policy_skip = nn.Linear(config.candidate_summary_dim, config.lstm_hidden_dim)
        self.policy_context_norm = nn.LayerNorm(config.lstm_hidden_dim)

        self.scene_value_skip = nn.Linear(config.token_dim, config.lstm_hidden_dim)
        self.spatial_value_skip = nn.Linear(config.spatial_summary_dim, config.lstm_hidden_dim)
        self.scalar_value_skip = nn.Linear(config.scalar_summary_dim, config.lstm_hidden_dim)
        self.event_value_skip = nn.Linear(config.event_summary_dim, config.lstm_hidden_dim)
        self.value_context_norm = nn.LayerNorm(config.lstm_hidden_dim)
        self.value_head = mlp(config.lstm_hidden_dim, 256, 1)
        if config.critic_privileged:
            # daybreak Critic 双头：win=P(win) logit（γ=1.0 MC）、
            # short=shaping 通道价值（γ 折）。输入 [value_context,
            # ReLU(priv_enc(对手手牌))]——特权信息只进 critic 头，
            # 不回流 trunk/策略特征。critic_lr 单独参数组。
            priv_in = config.max_opponent_cards * config.token_dim
            self.priv_encoder = mlp(priv_in, config.critic_priv_dim, config.critic_priv_dim)
            critic_in = config.lstm_hidden_dim + config.critic_priv_dim
            self.win_head = mlp(critic_in, 256, 1)
            self.short_head = mlp(critic_in, 256, 1)

        self.gate_head = mlp(config.lstm_hidden_dim, 256, 2)
        self.decoder_initial = nn.Linear(config.lstm_hidden_dim, config.decoder_hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.decoder_hidden_dim,
            num_heads=config.attention_heads,
            kdim=config.token_dim,
            vdim=config.token_dim,
            dropout=0.0,
            batch_first=True,
        )
        self.decoder_norm = nn.LayerNorm(config.decoder_hidden_dim)
        self.candidate_query = nn.Linear(config.decoder_hidden_dim, config.candidate_dim)
        self.candidate_key = nn.Linear(config.candidate_dim, config.candidate_dim)

        location_condition_width = config.decoder_hidden_dim + config.candidate_dim
        self.location_condition = mlp(location_condition_width, 256, 128)
        self.location_film = nn.Linear(128, 2 * config.spatial_hidden_channels)
        self.location_key = nn.Conv2d(config.spatial_hidden_channels, 128, kernel_size=1)
        self.location_query = mlp(location_condition_width, 256, 128)
        if config.location_head_stable:
            # 可学习有界温度标量（前向钳制至 [0.25, 3.0]），配合 QK-Norm 确保位置 logits 硬有界。
            self.location_log_scale = nn.Parameter(torch.zeros(()))
        self.no_target_embedding = nn.Parameter(torch.empty(128))
        nn.init.normal_(self.no_target_embedding, std=0.02)

        self.delay_offset_head = mlp(
            config.decoder_hidden_dim + config.candidate_dim + 128, 256, len(config.delay_offset_ms)
        )
        if config.delay_phase:
            self.delay_phase_bias = nn.Parameter(torch.zeros(2, len(config.delay_offset_ms)))
        self.delay_offset_embedding = nn.Embedding(len(config.delay_offset_ms), 32)
        self.action_embedding = mlp(config.candidate_dim + 128 + 32, 256, 128)
        autoregressive_width = 128 + config.shadow_feature_dim + config.candidate_summary_dim
        self.decoder_step = mlp(autoregressive_width, config.decoder_hidden_dim, config.decoder_hidden_dim)
        self.continue_head = mlp(config.decoder_hidden_dim + autoregressive_width, 256, 2)

        self._ppo_gate_temperature = 1.0
        self._ppo_action_temperature = 1.0
        self._ppo_continue_temperature = 1.0
        self._ppo_action_mix = 0.0
        # >0 → sample path also returns top-K location cells per GRID step
        # (PolicyOutputV4.search_topk) — кандидаты для placement search.
        self._ppo_search_topk = 0
        self._inference_delay_offset_max_ms: int | None = None
        self.register_buffer(
            "_inference_delay_offset_mask", torch.ones(len(config.delay_offset_ms), dtype=torch.bool), persistent=False
        )
        self._ppo_rollout_sampling = True
        self._ppo_location_head_fp32 = False
        self._initialize_action_priors()
        if config.lane_encoder:
            self.response_encoder = ResponseEncoder(config)
            if config.anticipation:
                self.anticipation_head = nn.Linear(config.lstm_hidden_dim, len(HORIZONS) * catalog.vocab_size)
            if config.opponent_prediction:
                self.opponent_head = OpponentHead(config, catalog.vocab_size)
                price = CARD_STATIC_FEATURE_NAMES.index("elixir_cost_over_10")
                self.register_buffer("opponent_costs", catalog.feature_tensors()[0][:, price] * 10, persistent=False)
            if config.anticipation or config.opponent_prediction:
                self.register_buffer("horizons", torch.tensor(HORIZONS, dtype=torch.long), persistent=False)
            # 用零初始化的有界残差学习每张牌在当前局势下的常用落点。
            self.cell_bias = nn.Linear(128, config.board_height * config.board_width)
            nn.init.zeros_(self.cell_bias.weight)
            nn.init.zeros_(self.cell_bias.bias)

    def _initialize_action_priors(self) -> None:
        gate = self.gate_head[-1]
        continuation = self.continue_head[-1]
        if not isinstance(gate, nn.Linear) or not isinstance(continuation, nn.Linear):
            raise TypeError("V4 categorical heads must end in Linear")
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.copy_(
                torch.log(
                    torch.tensor(
                        (1.0 - self.config.initial_act_probability, self.config.initial_act_probability),
                        dtype=gate.bias.dtype,
                        device=gate.bias.device,
                    )
                )
            )
            continuation.weight.zero_()
            continuation.bias.copy_(
                torch.log(
                    torch.tensor(
                        (1.0 - self.config.initial_second_probability, self.config.initial_second_probability),
                        dtype=continuation.bias.dtype,
                        device=continuation.bias.device,
                    )
                )
            )

    @property
    def ppo_gate_temperature(self) -> float:
        return self._ppo_gate_temperature

    @property
    def ppo_action_temperature(self) -> float:
        return self._ppo_action_temperature

    @property
    def ppo_continue_temperature(self) -> float:
        return self._ppo_continue_temperature

    @property
    def ppo_action_mix(self) -> float:
        return self._ppo_action_mix

    @property
    def ppo_rollout_sampling(self) -> bool:
        return self._ppo_rollout_sampling

    def set_ppo_gate_temperature(self, temperature: float) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("PPO gate temperature must be finite and positive")
        self._ppo_gate_temperature = float(temperature)

    def set_ppo_action_temperature(self, temperature: float) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("PPO action temperature must be finite and positive")
        self._ppo_action_temperature = float(temperature)

    def set_ppo_continue_temperature(self, temperature: float) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("PPO continue temperature must be finite and positive")
        self._ppo_continue_temperature = float(temperature)

    def set_ppo_action_mix(self, mix: float) -> None:
        # daybreak learner_mix：0=关（纯 action_temperature 采样/打分）；
        # >0 时 action 头行为/打分策略 = (1-mix)·π(action_temperature)
        # + mix·π(1.0)。
        if not math.isfinite(mix) or not 0.0 <= mix < 1.0:
            raise ValueError("PPO action mix must be finite and in [0,1)")
        self._ppo_action_mix = float(mix)

    @property
    def ppo_search_topk(self) -> int:
        return self._ppo_search_topk

    def set_ppo_search_topk(self, topk: int) -> None:
        if not isinstance(topk, int) or not 0 <= topk <= self.config.board_width * self.config.board_height:
            raise ValueError("PPO search top-K must be an int inside [0, board cells]")
        self._ppo_search_topk = int(topk)

    def set_inference_delay_offset_max_ms(self, maximum_ms: int | None) -> None:
        if maximum_ms is not None and maximum_ms not in self.config.delay_offset_ms:
            raise ValueError("inference delay limit must be a configured offset")
        self._inference_delay_offset_max_ms = maximum_ms
        self._inference_delay_offset_mask.copy_(
            torch.tensor(
                tuple(maximum_ms is None or offset <= maximum_ms for offset in self.config.delay_offset_ms),
                dtype=torch.bool,
                device=self._inference_delay_offset_mask.device,
            )
        )

    def set_ppo_rollout_sampling(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("PPO rollout sampling mode must be bool")
        self._ppo_rollout_sampling = enabled

    def set_ppo_location_head_fp32(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("PPO location-head precision mode must be bool")
        self._ppo_location_head_fp32 = enabled

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def initial_state(
        self, batch_size: int, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> RecurrentPolicyStateV4:
        reference = next(self.parameters())
        actual_device = reference.device if device is None else device
        actual_dtype = reference.dtype if dtype is None else dtype
        shape = (batch_size, self.config.lstm_hidden_dim)
        return RecurrentPolicyStateV4(
            hidden=torch.zeros(shape, device=actual_device, dtype=actual_dtype),
            cell=torch.zeros(shape, device=actual_device, dtype=actual_dtype),
        )

    def validate_observation(self, batch: UniversalSemanticBatchV4) -> None:
        batch.validate(
            self.config,
            card_vocab_size=self.catalog.vocab_size,
            ability_vocab_size=self.ability_catalog.vocab_size,
            entity_archetype_vocab_size=self.entity_archetype_catalog.vocab_size,
            effect_vocab_size=self.effect_catalog.vocab_size,
        )

    def encode_observation(self, batch: UniversalSemanticBatchV4, *, validate: bool = True,
                           trim_il_padding: bool = False) -> EncodedObservationV4:
        if validate:
            self.validate_observation(batch)
        if trim_il_padding:
            batch = batch.trim_il_padding()
        if self.config.lane_encoder:
            return self.lane_encoder(batch)
        effect_memory = getattr(self, "frozen_effect_memory", None)
        if effect_memory is None:
            effect_memory = self.effect_encoder.all_effects()
            profile_memory = self.mechanic_profile_encoder(effect_memory)
        else:
            profile_memory = self.frozen_profile_memory
        child_effects, tower_effects = self.active_effect_encoder(
            batch.active_effects,
            effect_memory=effect_memory,
            child_count=batch.groups.child_mask.shape[1],
            tower_count=batch.towers.mask.shape[1],
        )
        child_memory, local_slots = self.child_encoder(
            batch.groups, profile_memory=profile_memory, active_effect_memory=child_effects
        )
        group_tokens = self.group_encoder(batch.groups, local_slots, profile_memory=profile_memory)
        tower_tokens = self.tower_encoder(
            batch.towers, profile_memory=profile_memory, active_effect_memory=tower_effects
        )
        own_tokens = self.card_token_encoder(batch.own_cards, owner_type=0, profile_memory=profile_memory)
        opponent_tokens = self.card_token_encoder(batch.opponent_cards, owner_type=1, profile_memory=profile_memory)
        global_inputs = assemble_global_tokens(
            towers=batch.towers,
            tower_tokens=tower_tokens,
            own_cards=batch.own_cards,
            own_tokens=own_tokens,
            opponent_cards=batch.opponent_cards,
            opponent_tokens=opponent_tokens,
            groups=batch.groups,
            group_tokens=group_tokens,
        )
        (scene_state, token_memory, token_mask, own_card_memory, group_memory) = self.relation_transformer(
            global_inputs, batch.relation_edges
        )
        spatial_memory, spatial_summary = self.spatial_encoder(
            batch.explicit_spatial_planes,
            child_memory,
            batch.groups.child_position,
            batch.groups.child_extent,
            batch.groups.child_radius,
            batch.groups.child_mask,
        )
        scalar_summary = self.scalar_encoder(batch.match_scalars)
        event_summary = self.event_encoder(
            batch.events, group_memory=group_memory, token_memory=token_memory, profile_memory=profile_memory
        )
        previous_action_summary = self.previous_action_encoder(batch.previous_action, profile_memory=profile_memory)
        candidate_memory, candidate_summary = self.candidate_encoder(
            batch.candidates,
            own_card_memory=own_card_memory,
            group_memory=group_memory,
            child_memory=child_memory,
            profile_memory=profile_memory,
        )
        return EncodedObservationV4(
            scene_state=scene_state,
            token_memory=token_memory,
            token_mask=token_mask,
            own_card_memory=own_card_memory,
            group_memory=group_memory,
            child_memory=child_memory,
            spatial_memory=spatial_memory,
            spatial_summary=spatial_summary,
            scalar_summary=scalar_summary,
            event_summary=event_summary,
            previous_action_summary=previous_action_summary,
            candidate_memory=candidate_memory,
            candidate_summary=candidate_summary,
        )

    def _critic_priv_vec(self, critic_priv: CardSetV4 | None, batch_size: int, device: torch.device) -> Tensor:
        """对手私有手牌 → ReLU(priv_encoder) [B,critic_priv_dim]。

        特权信息只进 critic 头（value_context 之后拼接），不会回流
        trunk/策略特征——部署时 priv=None 给全零基线。
        """
        if not self.config.critic_privileged:
            raise ValueError("critic_privileged disabled")
        if critic_priv is None:
            return torch.zeros(batch_size, self.config.critic_priv_dim, device=device)
        if self.config.lane_encoder:
            tokens = self.lane_encoder.card_tokens(critic_priv, self.lane_encoder.card_table())
        else:
            profile_memory = self.mechanic_profile_encoder(self.effect_encoder.all_effects())
            tokens = self.card_token_encoder(critic_priv, owner_type=1, profile_memory=profile_memory)
        tokens = tokens * critic_priv.mask.unsqueeze(-1).to(tokens.dtype)
        return torch.relu(self.priv_encoder(tokens.reshape(batch_size, -1)))

    def advance_core(
        self, encoded: EncodedObservationV4, state: RecurrentPolicyStateV4, *,
        episode_start: Tensor | None = None, critic_priv_vec: Tensor | None = None,
    ) -> PolicyContextV4:
        batch_size = encoded.scene_state.shape[0]
        expected_state = (batch_size, self.config.lstm_hidden_dim)
        if tuple(state.hidden.shape) != expected_state or tuple(state.cell.shape) != (expected_state):
            raise ValueError("V4 recurrent state has the wrong shape")
        if episode_start is not None and (
            tuple(episode_start.shape) != (batch_size,) or episode_start.dtype != torch.bool
        ):
            raise ValueError("episode_start must be bool [B]")
        if training_core.training_ops is not None:
            next_hidden, next_cell = training_core.training_ops.recurrent_cell(
                self._core_input(encoded), state.hidden, state.cell, episode_start,
                *self.lstm_core.sequence_weights(),
            )
        else:
            if episode_start is None:
                keep = torch.ones(batch_size, 1, dtype=state.hidden.dtype, device=state.hidden.device)
            else:
                keep = (~episode_start).unsqueeze(-1).to(state.hidden.dtype)
            hidden = state.hidden * keep
            cell = state.cell * keep
            next_hidden, next_cell = self.lstm_core(self._core_input(encoded), (hidden, cell))
        return self._policy_context(encoded, next_hidden, next_cell, critic_priv_vec=critic_priv_vec)

    def _core_input(self, encoded: EncodedObservationV4) -> Tensor:
        return self.input_projection(
            torch.cat(
                (
                    encoded.scene_state,
                    encoded.spatial_summary,
                    encoded.scalar_summary,
                    encoded.event_summary,
                    encoded.previous_action_summary,
                    encoded.candidate_summary,
                ),
                dim=-1,
            )
        )

    def _policy_context(
        self, encoded: EncodedObservationV4, hidden: Tensor, cell: Tensor,
        *, critic_priv_vec: Tensor | None = None,
    ) -> PolicyContextV4:
        normalized = self.core_output_norm(hidden)
        policy_context = self.policy_context_norm(
            normalized
            + self.scene_policy_skip(encoded.scene_state)
            + self.spatial_policy_skip(encoded.spatial_summary)
            + self.candidate_policy_skip(encoded.candidate_summary)
        )
        value_context = self.value_context_norm(
            normalized
            + self.scene_value_skip(encoded.scene_state)
            + self.spatial_value_skip(encoded.spatial_summary)
            + self.scalar_value_skip(encoded.scalar_summary)
            + self.event_value_skip(encoded.event_summary)
        )
        if self.config.critic_privileged:
            if critic_priv_vec is None:
                critic_priv_vec = torch.zeros(
                    value_context.shape[0], self.config.critic_priv_dim,
                    dtype=value_context.dtype, device=value_context.device,
                )
            critic_in = torch.cat((value_context, critic_priv_vec.to(value_context.dtype)), dim=-1)
            # short 头=shaping 通道价值；win 头=P(win) logit
            # （adv 基线 v_win=tanh(w/2)，与 daybreak critic_targets 同式）
            value = self.short_head(critic_in).squeeze(-1)
            win_value = self.win_head(critic_in).squeeze(-1)
        else:
            value = self.value_head(value_context).squeeze(-1)
            win_value = torch.zeros_like(value)
        return PolicyContextV4(
            policy_context=policy_context,
            value_context=value_context,
            encoded=encoded,
            next_state=RecurrentPolicyStateV4(hidden=hidden, cell=cell),
            value=value,
            win_value=win_value,
        )

    def forward(
        self,
        batch: UniversalSemanticBatchV4,
        state: RecurrentPolicyStateV4,
        *,
        episode_start: Tensor | None = None,
        validate: bool = True,
        critic_priv: CardSetV4 | None = None,
    ) -> PolicyContextV4:
        priv_vec = (
            self._critic_priv_vec(critic_priv, batch.batch_size, batch.match_scalars.device)
            if self.config.critic_privileged
            else None
        )
        return self.advance_core(
            self.encode_observation(batch, validate=validate), state,
            episode_start=episode_start, critic_priv_vec=priv_vec,
        )

    def _decoder_context(self, base: Tensor, token_memory: Tensor, token_mask: Tensor) -> Tensor:
        attended, _ = self.cross_attention(
            base.unsqueeze(1),
            token_memory,
            token_memory,
            key_padding_mask=~token_mask,
            need_weights=False,
        )
        return self.decoder_norm(base + attended[:, 0])

    def candidate_logits(self, decoder_context: Tensor, candidate_memory: Tensor) -> Tensor:
        query = self.candidate_query(decoder_context)
        key = self.candidate_key(candidate_memory)
        return torch.einsum("bd,bcd->bc", query, key) / math.sqrt(self.config.candidate_dim)

    def _selected_candidate_memory(self, memory: Tensor, candidate_index: Tensor) -> Tensor:
        return gather_memory(memory, candidate_index[:, None])[:, 0]

    def _location_logits(
        self, decoder_context: Tensor, candidate_memory: Tensor, spatial_memory: Tensor, *, channels_last: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if self.config.location_head_stable:
            with torch.autocast(device_type=decoder_context.device.type, enabled=False):
                condition_input = torch.cat((decoder_context.float(), candidate_memory.float()), dim=-1)
                condition = self.location_condition(condition_input)
                raw_gamma, raw_beta = self.location_film(condition).chunk(2, dim=-1)
                gamma = torch.tanh(raw_gamma)
                beta = 2.0 * torch.tanh(raw_beta)
                conditioned = spatial_memory.float() * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
                if channels_last:
                    conditioned = conditioned.contiguous(memory_format=torch.channels_last)
                raw_keys = self.location_key(conditioned)
                key_dim = raw_keys.shape[1]
                keys = F.layer_norm(raw_keys.permute(0, 2, 3, 1), (key_dim,)).permute(0, 3, 1, 2)
                if not channels_last:
                    keys = keys.contiguous()
                query = F.layer_norm(self.location_query(condition_input), (key_dim,))
                scale = self.location_log_scale.float().clamp(math.log(0.25), math.log(3.0)).exp()
                logits = scale * torch.einsum("bd,bdhw->bhw", query, keys) / math.sqrt(key_dim)
                if self.config.lane_encoder:
                    bias = self.cell_bias(query).reshape_as(logits)
                    logits = logits + 4.0 * torch.tanh(0.25 * bias)
            return logits, keys
        if self._ppo_location_head_fp32:
            with torch.autocast(device_type=decoder_context.device.type, enabled=False):
                condition_input = torch.cat((decoder_context.float(), candidate_memory.float()), dim=-1)
                condition = self.location_condition(condition_input)
                gamma, beta = self.location_film(condition).chunk(2, dim=-1)
                conditioned = spatial_memory.float() * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
                keys = self.location_key(conditioned)
                query = self.location_query(condition_input)
                logits = torch.einsum("bd,bdhw->bhw", query, keys) / math.sqrt(query.shape[-1])
            return logits, keys
        condition_input = torch.cat((decoder_context, candidate_memory), dim=-1)
        condition = self.location_condition(condition_input)
        gamma, beta = self.location_film(condition).chunk(2, dim=-1)
        conditioned = spatial_memory * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        keys = self.location_key(conditioned)
        query = self.location_query(condition_input)
        logits = torch.einsum("bd,bdhw->bhw", query, keys) / math.sqrt(query.shape[-1])
        return logits, keys

    def _target_feature(self, keys: Tensor, target_cell: Tensor, grid: Tensor) -> Tensor:
        safe = target_cell.clamp_min(0)
        gathered = keys.flatten(2).gather(2, safe[:, None, None].expand(-1, keys.shape[1], 1))[:, :, 0]
        return torch.where(grid[:, None], gathered, self.no_target_embedding[None].expand_as(gathered))

    def _delay_offset_logits(
        self, decoder_context: Tensor, candidate_memory: Tensor, target_feature: Tensor, remaining_time: Tensor,
    ) -> Tensor:
        logits = self.delay_offset_head(torch.cat((decoder_context, candidate_memory, target_feature), dim=-1))
        if self.config.delay_phase:
            # 仅从当前观测恢复决策窗序号。FP16 存储的最大时钟误差小于半个决策窗。
            windows = (1 - remaining_time.float()) * (NATIVE_GAMEPLAY_END_TICK / self.config.decision_ticks)
            phase = windows.round().long().remainder(2)
            # 零初始化不改变初始分布，放大偏置梯度以适配全网共享的学习率。
            logits = logits.float() + 4 * self.delay_phase_bias.index_select(0, phase)
        return logits

    def _action_embedding(self, candidate_memory: Tensor, target_feature: Tensor, delay_offset_bin: Tensor) -> Tensor:
        return self.action_embedding(
            torch.cat((candidate_memory, target_feature, self.delay_offset_embedding(delay_offset_bin)), dim=-1)
        )

    def _resolve_candidate_indices(self, batch: UniversalSemanticBatchV4, actions: ActionSequenceV4) -> Tensor:
        active = (
            torch.arange(self.config.max_micro_actions, device=actions.gate.device)[None]
            < actions.micro_action_count[:, None]
        )
        matches = (batch.candidates.uid[:, None, :] == actions.candidate_uid[:, :, None]) & batch.candidates.mask[
            :, None, :
        ]
        match_count = matches.sum(dim=-1)
        if torch.any(active & (match_count != 1)):
            raise ValueError("stored candidate UID is missing or ambiguous")
        resolved = matches.to(torch.long).argmax(dim=-1)
        return torch.where(active, resolved, torch.full_like(resolved, -1))

    @staticmethod
    def _choice(distribution: Categorical, *, sample: bool) -> Tensor:
        return distribution.sample() if sample else distribution.logits.argmax(dim=-1)

    def act_with_uniforms(
        self, batch: UniversalSemanticBatchV4, state: RecurrentPolicyStateV4, *, episode_start: Tensor,
        uniforms: Tensor, action_temperature: float = 0.05,
    ) -> PolicyOutputV4:
        """离线部署时显式传入随机数，保证安卓与桌面可重放同一组分类采样。

        每步依次消费出牌门、第一张的卡/位置/延迟、继续门、第二张的卡/位置/延迟。
        取值为 [0, 1)，负数表示该头取最大概率。训练与原在线入口的随机流不受影响。
        """
        if tuple(uniforms.shape) != (batch.batch_size, 8):
            raise ValueError("离线策略每个样本需要 8 个采样值")
        context = self.forward(batch, state, episode_start=episode_start, validate=False)
        return self._decode(
            batch, context, sample=False, forced_actions=None, gate_temperature=1.0,
            action_temperature=action_temperature, continue_temperature=1.0, validate=False, uniforms=uniforms,
        )

    def _decode(
        self,
        batch: UniversalSemanticBatchV4,
        context: PolicyContextV4,
        *,
        sample: bool,
        forced_actions: ActionSequenceV4 | None,
        gate_temperature: float,
        action_temperature: float,
        continue_temperature: float,
        validate: bool,
        preselected_gate: Tensor | None = None,
        include_gate_diag: bool = False,
        action_mix: float = 0.0,
        skip_wait_actions: bool = False,
        skip_unused_second: bool = False,
        uniforms: Tensor | None = None,
        teacher_rows: Tensor | None = None,
    ) -> PolicyOutputV4 | ActionSequenceV4:
        def choose(distribution: Categorical, index: int) -> Tensor:
            if uniforms is None:
                return self._choice(distribution, sample=sample)
            # 以累计概率末项归一化，避免单精度求和误差选中尾部的非法候选。
            cdf = distribution.probs.cumsum(dim=-1)
            draw = uniforms[:, index : index + 1]
            picked = ((cdf / cdf[:, -1:]) > draw).to(torch.long).argmax(dim=-1)
            return torch.where(draw[:, 0] < 0, distribution.logits.argmax(dim=-1), picked)

        config = self.config
        actions_only = teacher_rows is not None
        candidates = batch.candidates if teacher_rows is None else batch.candidates.index_select(teacher_rows)
        batch_size, candidate_count = candidates.mask.shape
        policy_context = context.policy_context
        remaining_time = batch.match_scalars[:, REMAINING_TIME]
        token_memory, token_mask = context.encoded.token_memory, context.encoded.token_mask
        if teacher_rows is not None:
            policy_context = policy_context.index_select(0, teacher_rows)
            remaining_time = remaining_time.index_select(0, teacher_rows)
            token_memory = token_memory.index_select(0, teacher_rows)
            token_mask = token_mask.index_select(0, teacher_rows)
        device, dtype = policy_context.device, policy_context.dtype
        if forced_actions is not None:
            if validate:
                forced_actions.validate(config, candidate_count=candidate_count)

        initial_legal = ShadowCandidateLegality.initial_mask(candidates)
        if actions_only:
            gate = torch.full((batch_size,), GATE_ACT, device=device, dtype=torch.long)
        else:
            gate_logits = self.gate_head(policy_context)
            gate_mask = torch.stack(
                (torch.ones(batch_size, dtype=torch.bool, device=device), initial_legal.any(dim=-1)), dim=-1
            )
            gate_distribution = _distribution(gate_logits, mask=gate_mask, temperature=gate_temperature, validate=validate)
            gate_diag = GateDiagV4(
                logits=gate_logits, probs=gate_distribution.probs, act_allowed=gate_mask[:, 1],
                legal_candidate_count=initial_legal.to(torch.long).sum(dim=-1),
            ) if include_gate_diag else None
            if forced_actions is not None and preselected_gate is not None:
                raise ValueError("forced actions and a preselected gate are mutually exclusive")
            gate = (forced_actions.gate if forced_actions is not None else preselected_gate
                    if preselected_gate is not None else choose(gate_distribution, 0))
            if tuple(gate.shape) != (batch_size,):
                raise ValueError("preselected gate has the wrong batch shape")
            if validate and torch.any(~gate_mask.gather(1, gate[:, None])[:, 0]):
                raise ValueError("stored gate choice is illegal")
            gate_log_prob = gate_distribution.log_prob(gate)
            gate_entropy = gate_distribution.entropy()
        act = gate == GATE_ACT
        if skip_wait_actions and forced_actions is not None:
            active = act.nonzero(as_tuple=False).flatten()
            if active.numel() < batch_size:
                # 全 WAIT 的批仍保留一个零梯度分支，使 DDP 和优化器看到与稠密解码相同的参数。
                if active.numel() == 0:
                    active = torch.zeros(1, dtype=torch.long, device=device)
                decoded = self._decode(
                    batch.index_select(active), context.index_select(active), sample=False,
                    forced_actions=forced_actions.index_select(active), gate_temperature=gate_temperature,
                    action_temperature=action_temperature, continue_temperature=continue_temperature,
                    validate=validate, action_mix=action_mix, skip_unused_second=skip_unused_second,
                )
                selected_components = decoded.action_components
                if selected_components is None:
                    raise RuntimeError("专家动作解码缺少动作分量")
                components = {
                    name: base.index_copy(0, active, selected)
                    for name, base, selected in (
                        ("gate_log_prob", gate_log_prob, selected_components.gate_log_prob),
                        ("gate_entropy", gate_entropy, selected_components.gate_entropy),
                    )
                }
                for item in fields(ActionEvaluationComponentsV4):
                    if item.name in components or item.name == "target_log_probs":
                        continue
                    selected = getattr(selected_components, item.name)
                    components[item.name] = selected.new_zeros((batch_size, *selected.shape[1:])).index_copy(
                        0, active, selected,
                    )
                return PolicyOutputV4(
                    actions=forced_actions,
                    log_prob=gate_log_prob.index_copy(0, active, decoded.log_prob),
                    entropy=gate_entropy.index_copy(0, active, decoded.entropy),
                    value=context.value,
                    next_state=context.next_state,
                    win_value=context.win_value,
                    action_components=ActionEvaluationComponentsV4(**components),
                )

        shadow = ShadowCandidateLegality(candidates, config)
        resolved = None if forced_actions is None else self._resolve_candidate_indices(batch, forced_actions)

        candidate_index = torch.full((batch_size, config.max_micro_actions), -1, dtype=torch.long, device=device)
        candidate_uid = torch.full_like(candidate_index, -1)
        target_cell = torch.full_like(candidate_index, -1)
        delay_offset_bin = torch.full_like(candidate_index, -1)
        if not actions_only:
            candidate_log_prob = torch.zeros(batch_size, config.max_micro_actions, dtype=dtype, device=device)
            candidate_entropy = torch.zeros_like(candidate_log_prob)
            target_log_prob = torch.zeros_like(candidate_log_prob)
            target_entropy = torch.zeros_like(candidate_log_prob)
            delay_offset_log_prob = torch.zeros_like(candidate_log_prob)
            delay_offset_log_probs = torch.zeros(
                batch_size, config.max_micro_actions, len(config.delay_offset_ms), dtype=dtype, device=device
            )
            delay_offset_legal_mask = torch.zeros_like(delay_offset_log_probs, dtype=torch.bool)
            delay_offset_entropy = torch.zeros_like(candidate_log_prob)
            continue_log_prob = torch.zeros(batch_size, dtype=dtype, device=device)
            continue_entropy = torch.zeros_like(continue_log_prob)
            board_cells = config.board_width * config.board_height
            target_log_probs = torch.zeros(
                batch_size, config.max_micro_actions, board_cells, dtype=dtype, device=device
            )
            search_topk = (
                torch.full((batch_size, config.max_micro_actions, self._ppo_search_topk), -1,
                           dtype=torch.long, device=device)
                if sample and self._ppo_search_topk > 0 else None
            )

        card_memory = (
            self.response_encoder(context.policy_context, context.encoded)
            if self.config.lane_encoder else context.encoded.candidate_memory
        )
        spatial_memory = (
            self.placement_encoder(batch, context.encoded)
            if self.config.lane_encoder else context.encoded.spatial_memory
        )
        if teacher_rows is not None:
            card_memory = card_memory.index_select(0, teacher_rows)
            spatial_memory = spatial_memory.index_select(0, teacher_rows)
        decoder_base = self.decoder_initial(policy_context)
        decoder_context = self._decoder_context(decoder_base, token_memory, token_mask)
        active = act
        second = torch.zeros(batch_size, dtype=torch.bool, device=device)

        legal_candidates = initial_legal
        for step in range(config.max_micro_actions):
            if validate and torch.any(active & ~legal_candidates.any(dim=-1)):
                raise ValueError("active decoder step has no legal candidate")
            candidate_distribution = _distribution(
                self.candidate_logits(decoder_context, card_memory),
                mask=legal_candidates,
                temperature=action_temperature,
                validate=validate,
                mix=action_mix,
            )
            selected_candidate = (
                resolved[:, step].clamp_min(0)
                if resolved is not None
                else choose(candidate_distribution, 1 + 4 * step)
            )
            if validate and torch.any(active & ~legal_candidates.gather(1, selected_candidate[:, None])[:, 0]):
                raise ValueError("stored candidate is illegal under shadow state")
            selected_memory = self._selected_candidate_memory(card_memory, selected_candidate)
            selected_mode = candidates.target_mode.gather(1, selected_candidate[:, None])[:, 0]
            location_logits, location_keys = self._location_logits(
                decoder_context, selected_memory, spatial_memory
            )
            if step == 0:
                placement = candidates.placement.gather(
                    1, selected_candidate[:, None, None, None].expand(-1, 1, config.board_height, config.board_width)
                )[:, 0]
            else:
                placement = shadow.selected_placement(selected_candidate)
            location_distribution = _distribution(
                location_logits.flatten(1), mask=placement.flatten(1),
                temperature=action_temperature, validate=validate,
                mix=action_mix,
            )
            grid = active & (selected_mode == TARGET_GRID)
            selected_target = (
                forced_actions.target_cell[:, step].clamp_min(0)
                if forced_actions is not None
                else choose(location_distribution, 2 + 4 * step)
            )
            if validate and torch.any(grid & ~placement.flatten(1).gather(1, selected_target[:, None])[:, 0]):
                raise ValueError("stored target cell is illegal")
            if (
                validate
                and forced_actions is not None
                and torch.any(active & ~grid & (forced_actions.target_cell[:, step] != -1))
            ):
                raise ValueError("non-GRID candidate must use target cell -1")
            selected_target = torch.where(grid, selected_target, torch.full_like(selected_target, -1))
            target_feature = self._target_feature(location_keys, selected_target, grid)
            delay_offset_mask = shadow.delay_offset_mask(step=step)
            if forced_actions is None:
                delay_offset_mask &= self._inference_delay_offset_mask[None]
            delay_distribution = _distribution(
                self._delay_offset_logits(
                    decoder_context, selected_memory, target_feature, remaining_time,
                ),
                mask=delay_offset_mask,
                temperature=action_temperature,
                validate=validate,
                mix=action_mix,
            )
            selected_delay = (
                forced_actions.delay_offset_bin[:, step].clamp_min(0)
                if forced_actions is not None
                else choose(delay_distribution, 3 + 4 * step)
            )
            if validate and torch.any(active & ~delay_offset_mask.gather(1, selected_delay[:, None])[:, 0]):
                raise ValueError("stored delay offsets must preserve action order")
            if not actions_only:
                candidate_log_prob[:, step] = candidate_distribution.log_prob(selected_candidate) * active
                candidate_entropy[:, step] = candidate_distribution.entropy() * active
                target_log_prob[:, step] = location_distribution.log_prob(selected_target.clamp_min(0)) * grid
                target_entropy[:, step] = location_distribution.entropy() * grid
                target_log_probs[:, step] = location_distribution.logits
                if search_topk is not None:
                    k = min(self._ppo_search_topk, board_cells)
                    search_topk[:, step, :k] = torch.where(
                        grid[:, None], location_distribution.logits.topk(k, dim=-1).indices,
                        torch.full((batch_size, k), -1, dtype=torch.long, device=device),
                    )
                delay_offset_log_prob[:, step] = delay_distribution.log_prob(selected_delay) * active
                delay_offset_log_probs[:, step] = delay_distribution.logits
                delay_offset_legal_mask[:, step] = delay_offset_mask
                delay_offset_entropy[:, step] = delay_distribution.entropy() * active
            candidate_index[:, step] = torch.where(active, selected_candidate, candidate_index[:, step])
            selected_uid = candidates.uid.gather(1, selected_candidate[:, None])[:, 0]
            candidate_uid[:, step] = torch.where(active, selected_uid, candidate_uid[:, step])
            target_cell[:, step] = torch.where(active, selected_target, target_cell[:, step])
            delay_offset_bin[:, step] = torch.where(active, selected_delay, delay_offset_bin[:, step])

            if step == 0:
                first_action_embedding = self._action_embedding(selected_memory, target_feature, selected_delay)
                shadow.apply(active, selected_candidate, selected_target, selected_delay, step=step,
                             fixed_shape=uniforms is not None)
                remaining_mask = shadow.candidate_mask()
                legal_candidates = remaining_mask
                pool = self.lane_encoder.pool if self.config.lane_encoder else self.candidate_encoder.pool
                remaining_summary = pool(card_memory, remaining_mask)
                shadow_features = shadow.shadow_features(step=1, legal=remaining_mask)
                autoregressive = torch.cat((first_action_embedding, shadow_features, remaining_summary), dim=-1)
                continue_distribution = _distribution(
                    self.continue_head(torch.cat((decoder_context, autoregressive), dim=-1)),
                    mask=torch.stack(
                        (torch.ones(batch_size, dtype=torch.bool, device=device), remaining_mask.any(dim=-1)), dim=-1
                    ),
                    temperature=continue_temperature,
                    validate=validate,
                )
                continue_choice = (
                    (forced_actions.micro_action_count == 2).to(torch.long)
                    if forced_actions is not None
                    else choose(continue_distribution, 4)
                )
                if validate and torch.any(act & (continue_choice == 1) & ~remaining_mask.any(dim=-1)):
                    raise ValueError("stored SECOND choice has no legal candidate")
                if not actions_only:
                    continue_log_prob = continue_distribution.log_prob(continue_choice) * act
                    continue_entropy = continue_distribution.entropy() * act
                second = act & (continue_choice == 1)
                active = second
                if skip_unused_second and forced_actions is not None and not second.any():
                    # 单动作专家批不计算第二次落点；仍保留继续出牌的监督和优化器的零梯度。
                    continue_log_prob = continue_log_prob + self.decoder_step(autoregressive).sum(-1) * 0.0
                    break
                decoder_context = self._decoder_context(
                    decoder_base + self.decoder_step(autoregressive), token_memory, token_mask
                )

        micro_action_count = act.to(torch.long) + second.to(torch.long)
        actions = ActionSequenceV4(
            gate=gate,
            micro_action_count=micro_action_count,
            candidate_index=candidate_index,
            candidate_uid=candidate_uid,
            target_cell=target_cell,
            delay_offset_bin=delay_offset_bin,
        )
        if validate:
            actions.validate(config, candidate_count=candidate_count)
        if actions_only:
            return actions
        components = ActionEvaluationComponentsV4(
            gate_log_prob=gate_log_prob,
            gate_entropy=gate_entropy,
            candidate_log_prob=candidate_log_prob,
            candidate_entropy=candidate_entropy,
            target_log_prob=target_log_prob,
            target_entropy=target_entropy,
            delay_offset_log_prob=delay_offset_log_prob,
            delay_offset_log_probs=delay_offset_log_probs,
            delay_offset_legal_mask=delay_offset_legal_mask,
            delay_offset_entropy=delay_offset_entropy,
            continue_log_prob=continue_log_prob,
            continue_entropy=continue_entropy,
            target_log_probs=target_log_probs,
        )
        total_log_prob = (
            gate_log_prob
            + candidate_log_prob.sum(dim=-1)
            + target_log_prob.sum(dim=-1)
            + delay_offset_log_prob.sum(dim=-1)
            + continue_log_prob
        )
        total_entropy = (
            gate_entropy
            + candidate_entropy.sum(dim=-1)
            + target_entropy.sum(dim=-1)
            + delay_offset_entropy.sum(dim=-1)
            + continue_entropy
        )
        return PolicyOutputV4(
            actions=actions,
            log_prob=total_log_prob,
            entropy=total_entropy,
            value=context.value,
            next_state=context.next_state,
            win_value=context.win_value,
            action_components=components,
            gate_diag=gate_diag,
            search_topk=search_topk,
        )

    def _select_action(
        self,
        batch: UniversalSemanticBatchV4,
        context: PolicyContextV4,
        *,
        sample: bool,
        validate: bool,
        preselected_act: bool = False,
        include_gate_diag: bool = False,
    ) -> PolicyOutputV4:
        return self._decode(
            batch,
            context,
            sample=sample,
            forced_actions=None,
            gate_temperature=self.ppo_gate_temperature if sample else 1.0,
            action_temperature=self.ppo_action_temperature if sample else 1.0,
            continue_temperature=self.ppo_continue_temperature if sample else 1.0,
            validate=validate,
            preselected_gate=(
                torch.full((batch.batch_size,), GATE_ACT, dtype=torch.long, device=context.policy_context.device)
                if preselected_act
                else None
            ),
            include_gate_diag=include_gate_diag,
            action_mix=self.ppo_action_mix if sample else 0.0,
        )

    def act(
        self,
        batch: UniversalSemanticBatchV4,
        state: RecurrentPolicyStateV4,
        *,
        episode_start: Tensor | None = None,
        validate: bool = True,
        include_gate_diag: bool = False,
        critic_priv: CardSetV4 | None = None,
    ) -> PolicyOutputV4:
        context = self.forward(batch, state, episode_start=episode_start, validate=validate, critic_priv=critic_priv)
        return self._select_action(batch, context, sample=False,
                                   validate=validate,
                                   include_gate_diag=include_gate_diag)

    def sample_for_ppo_rollout(
        self,
        batch: UniversalSemanticBatchV4,
        state: RecurrentPolicyStateV4,
        *,
        episode_start: Tensor | None = None,
        validate: bool = True,
        gate_temperature: float | None = None,
        action_temperature: float | None = None,
        continue_temperature: float | None = None,
        critic_priv: CardSetV4 | None = None,
    ) -> PolicyOutputV4:
        context = self.forward(batch, state, episode_start=episode_start, validate=validate, critic_priv=critic_priv)
        if gate_temperature is not None or action_temperature is not None or continue_temperature is not None:
            return self._decode(
                batch,
                context,
                sample=self.ppo_rollout_sampling,
                forced_actions=None,
                gate_temperature=(
                    self.ppo_gate_temperature if gate_temperature is None else gate_temperature
                ),
                action_temperature=(
                    self.ppo_action_temperature if action_temperature is None else action_temperature
                ),
                continue_temperature=(
                    self.ppo_continue_temperature if continue_temperature is None else continue_temperature
                ),
                validate=validate,
                action_mix=self.ppo_action_mix,
            )
        return self._select_action(batch, context, sample=self.ppo_rollout_sampling, validate=validate)

    def decode_teacher_actions(
        self, batch: UniversalSemanticBatchV4, context: PolicyContextV4, rows: Tensor,
    ) -> ActionSequenceV4:
        """在原顺序解码已选出手的老师视角，保留各采样头的随机数消耗。"""
        if self.config.lane_encoder or self.training:
            raise ValueError("教师动作解码需要评估模式的原版 V4")
        sample = self.ppo_rollout_sampling
        return self._decode(
            batch, context, sample=sample, forced_actions=None, validate=False,
            gate_temperature=self.ppo_gate_temperature if sample else 1.0,
            action_temperature=self.ppo_action_temperature if sample else 1.0,
            continue_temperature=self.ppo_continue_temperature if sample else 1.0,
            action_mix=self.ppo_action_mix if sample else 0.0, teacher_rows=rows,
        )

    def act_after_preselected_act(
        self, batch: UniversalSemanticBatchV4, context: PolicyContextV4, *, validate: bool = True
    ) -> PolicyOutputV4:
        """Argmax downstream heads for rows whose gate is already ACT."""
        return self._select_action(batch, context, sample=False, validate=validate, preselected_act=True)

    def evaluate_actions(
        self,
        batch: UniversalSemanticBatchV4,
        state: RecurrentPolicyStateV4,
        actions: ActionSequenceV4,
        *,
        episode_start: Tensor | None = None,
        gate_temperature: float | None = None,
        action_temperature: float | None = None,
        continue_temperature: float | None = None,
        action_mix: float | None = None,
        validate: bool = True,
    ) -> PolicyOutputV4:
        context = self.forward(batch, state, episode_start=episode_start, validate=validate)
        return self._decode(
            batch,
            context,
            sample=False,
            forced_actions=actions,
            gate_temperature=(self.ppo_gate_temperature if gate_temperature is None else gate_temperature),
            action_temperature=(self.ppo_action_temperature if action_temperature is None else action_temperature),
            continue_temperature=(
                self.ppo_continue_temperature if continue_temperature is None else continue_temperature
            ),
            validate=validate,
            action_mix=(self.ppo_action_mix if action_mix is None else action_mix),
        )

    def _evaluate_sparse_forced_actions(
        self,
        batch: UniversalSemanticBatchV4,
        context: PolicyContextV4,
        actions: ActionSequenceV4,
        *,
        gate_temperature: float,
        action_temperature: float,
        continue_temperature: float,
        validate: bool,
        conditioned_gate_mask: Tensor | None = None,
        return_log_prob_components: bool = False,
        return_target_log_probs: bool = False,
        action_mix: float = 0.0,
    ) -> tuple[Tensor, ...]:
        """Evaluate WAIT rows with the gate alone and decode only ACT rows.

        The dense decoder masks every downstream action term to zero for WAIT,
        but still executes both autoregressive spatial decoders for those rows.
        PPO rollouts are overwhelmingly WAIT, so evaluating the exact same
        forced-action likelihood on the ACT subset avoids work that cannot
        contribute either a value or a gradient.
        """

        candidates = batch.candidates
        batch_size = batch.batch_size
        device = context.policy_context.device
        initial_legal = ShadowCandidateLegality.initial_mask(candidates)
        gate_mask = torch.stack(
            (torch.ones(batch_size, dtype=torch.bool, device=device), initial_legal.any(dim=-1)), dim=-1
        )
        gate_distribution = _distribution(
            self.gate_head(context.policy_context), mask=gate_mask, temperature=gate_temperature, validate=validate
        )
        if validate and torch.any(~gate_mask.gather(1, actions.gate[:, None])[:, 0]):
            raise ValueError("stored gate choice is illegal")
        log_prob = gate_distribution.log_prob(actions.gate)
        entropy = gate_distribution.entropy()
        if conditioned_gate_mask is not None:
            if conditioned_gate_mask.dtype != torch.bool or tuple(conditioned_gate_mask.shape) != (batch_size,):
                raise ValueError("conditioned gate mask must be bool [B]")
            log_prob = torch.where(conditioned_gate_mask, torch.zeros_like(log_prob), log_prob)
            entropy = torch.where(conditioned_gate_mask, torch.zeros_like(entropy), entropy)
        zero_component = torch.zeros_like(log_prob)
        log_prob_components = torch.stack(
            (log_prob, zero_component, zero_component, zero_component, zero_component), dim=-1
        )

        active_indices = (actions.gate == GATE_ACT).nonzero(as_tuple=False).flatten()
        if active_indices.numel() == 0:
            # The historical dense decoder touched every action-head
            # parameter and therefore materialized zero gradients for them.
            # Keep that optimizer-visible behavior without running the heads.
            zero_dependency = self.no_target_embedding.reshape(-1)[0].to(log_prob.dtype) * 0.0
            decoder_modules = (
                self.decoder_initial,
                self.cross_attention,
                self.decoder_norm,
                self.candidate_query,
                self.candidate_key,
                self.location_condition,
                self.location_film,
                self.location_key,
                self.location_query,
                self.delay_offset_head,
                self.delay_offset_embedding,
                self.action_embedding,
                self.decoder_step,
                self.continue_head,
            )
            if self.config.lane_encoder:
                decoder_modules += (self.placement_encoder, self.cell_bias, self.response_encoder)
            for module in decoder_modules:
                for parameter in module.parameters():
                    if parameter.requires_grad:
                        zero_dependency = zero_dependency + parameter.reshape(-1)[0].to(log_prob.dtype) * 0.0
            result = (log_prob + zero_dependency, entropy)
            if return_log_prob_components:
                result = (*result, log_prob_components)
            if return_target_log_probs:
                board_cells = self.config.board_width * self.config.board_height
                result = (*result, torch.zeros(
                    batch_size, self.config.max_micro_actions, board_cells,
                    dtype=log_prob.dtype, device=device))
            return result

        active_output = self._decode(
            batch.index_select(active_indices),
            context.index_select(active_indices),
            sample=False,
            forced_actions=actions.index_select(active_indices),
            gate_temperature=gate_temperature,
            action_temperature=action_temperature,
            continue_temperature=continue_temperature,
            validate=validate,
            action_mix=action_mix,
        )
        active_log_prob = active_output.log_prob
        active_entropy = active_output.entropy
        if active_output.action_components is None:
            raise RuntimeError("sparse ACT evaluation lacks head components")
        active_components = _reduce_log_prob_components_v4(active_output.action_components)
        if conditioned_gate_mask is not None:
            active_conditioned = conditioned_gate_mask.index_select(0, active_indices)
            active_log_prob = active_log_prob - torch.where(
                active_conditioned,
                active_output.action_components.gate_log_prob,
                torch.zeros_like(active_output.action_components.gate_log_prob),
            )
            active_entropy = active_entropy - torch.where(
                active_conditioned,
                active_output.action_components.gate_entropy,
                torch.zeros_like(active_output.action_components.gate_entropy),
            )
            active_components[:, 0] = torch.where(
                active_conditioned, torch.zeros_like(active_components[:, 0]), active_components[:, 0]
            )
        result = (
            log_prob.index_copy(0, active_indices, active_log_prob),
            entropy.index_copy(0, active_indices, active_entropy),
        )
        if return_log_prob_components:
            result = (*result, log_prob_components.index_copy(0, active_indices, active_components))
        if return_target_log_probs:
            board_cells = self.config.board_width * self.config.board_height
            full_target_log_probs = torch.zeros(
                batch_size, self.config.max_micro_actions, board_cells,
                dtype=log_prob.dtype, device=device)
            active_target_log_probs = active_output.action_components.target_log_probs
            if active_target_log_probs is not None:
                full_target_log_probs = full_target_log_probs.index_copy(
                    0, active_indices, active_target_log_probs)
            result = (*result, full_target_log_probs)
        return result

    def evaluate_encoded_actions(
        self,
        batch: UniversalSemanticBatchV4,
        encoded: EncodedObservationV4,
        state: RecurrentPolicyStateV4,
        actions: ActionSequenceV4,
        *,
        episode_start: Tensor | None = None,
        gate_temperature: float | None = None,
        action_temperature: float | None = None,
        continue_temperature: float | None = None,
        action_mix: float | None = None,
        critic_priv: CardSetV4 | None = None,
        validate: bool = True,
    ) -> PolicyOutputV4:
        """Evaluate actions after a caller has batch-encoded observations."""

        priv_vec = (
            self._critic_priv_vec(critic_priv, batch.batch_size, batch.match_scalars.device)
            if self.config.critic_privileged
            else None
        )
        context = self.advance_core(encoded, state, episode_start=episode_start, critic_priv_vec=priv_vec)
        return self._decode(
            batch,
            context,
            sample=False,
            forced_actions=actions,
            gate_temperature=(self.ppo_gate_temperature if gate_temperature is None else gate_temperature),
            action_temperature=(self.ppo_action_temperature if action_temperature is None else action_temperature),
            continue_temperature=(
                self.ppo_continue_temperature if continue_temperature is None else continue_temperature
            ),
            validate=validate,
            action_mix=(self.ppo_action_mix if action_mix is None else action_mix),
        )

    def imitation_context(
        self, encoded: EncodedObservationV4, state: RecurrentPolicyStateV4, episode_start: Tensor, *, fused_lstm: bool,
    ) -> tuple[PolicyContextV4, RecurrentPolicyStateV4]:
        """仅由观测与初始状态递推，供专家似然和自主选牌共用。"""
        native = training_core.training_ops
        if native is None:
            raise RuntimeError("批量模仿学习需要 C++ 训练核心")
        time_steps, batch_size = episode_start.shape
        expected_state = (batch_size, self.config.lstm_hidden_dim)
        if state.hidden.shape != expected_state or state.cell.shape != expected_state:
            raise ValueError("V4 recurrent state has the wrong shape")
        core_input = self._core_input(encoded).reshape(time_steps, batch_size, -1)
        if fused_lstm and not episode_start[1:].any():
            hidden, h, c = native.recurrent_sequence(
                core_input, state.hidden, state.cell, episode_start[0],
                self.lstm_core.sequence_weights(), self.training,
            )
            final_hidden, final_cell = h[0], c[0]
        else:
            hidden, final_hidden, final_cell = native.recurrent_cells(
                core_input, state.hidden, state.cell, episode_start,
                *self.lstm_core.sequence_weights(),
            )
        hidden = hidden.flatten(0, 1)
        context = self._policy_context(encoded, hidden, torch.zeros_like(hidden))
        return context, RecurrentPolicyStateV4(hidden=final_hidden, cell=final_cell)

    def evaluate_imitation_sequence(
        self,
        batch: UniversalSemanticBatchV4,
        encoded: EncodedObservationV4,
        state: RecurrentPolicyStateV4,
        actions: ActionSequenceV4,
        episode_start: Tensor,
        *,
        gate_temperature: float | None,
        action_temperature: float | None,
        continue_temperature: float | None,
        validate: bool,
        fused_lstm: bool = False,
    ) -> PolicyOutputV4:
        """按时间递推状态，在展平的 [T*B] 维度上计算专家动作。"""
        context, final_state = self.imitation_context(encoded, state, episode_start, fused_lstm=fused_lstm)
        output = self._decode(
            batch, context, sample=False, forced_actions=actions,
            gate_temperature=self.ppo_gate_temperature if gate_temperature is None else gate_temperature,
            action_temperature=self.ppo_action_temperature if action_temperature is None else action_temperature,
            continue_temperature=self.ppo_continue_temperature if continue_temperature is None else continue_temperature,
            validate=validate,
            action_mix=self.ppo_action_mix,
            skip_wait_actions=True, skip_unused_second=fused_lstm and self.config.lane_encoder,
        )
        output.next_state = final_state
        if self.training and self.config.anticipation:
            # 标签在模型外构造。只从当前循环状态预测，不向策略回传后续观测。
            output.anticipation_logits = self.anticipation_head(context.policy_context)
        if self.config.opponent_prediction:
            start = 1 + batch.towers.mask.shape[1] + batch.own_cards.mask.shape[1]
            cards = batch.opponent_cards
            output.opponent_logits = self.opponent_head(
                context.policy_context, encoded.token_memory[:, start:start + cards.mask.shape[1]],
                cards.card_vocab_id, cards.mask,
            )
        return output

    def evaluate_encoded_action_sequence(
        self,
        batch: UniversalSemanticBatchV4,
        encoded: EncodedObservationV4,
        state: RecurrentPolicyStateV4,
        actions: ActionSequenceV4,
        episode_start: Tensor,
        *,
        time_steps: int,
        gate_temperature: float | None = None,
        action_temperature: float | None = None,
        continue_temperature: float | None = None,
        conditioned_gate_mask: Tensor | None = None,
        return_log_prob_components: bool = False,
        return_target_log_probs: bool = False,
        action_mix: float | None = None,
        critic_priv: CardSetV4 | None = None,
        validate: bool = True,
    ) -> tuple:
        """Evaluate a one-episode sequence with the fused LSTM backend.

        Returns ``(log_prob, entropy, value, state, win_value)`` — plus the
        per-head log-prob components when ``return_log_prob_components`` is
        set.

        PPO waves contain one episode per recurrent lane.  Flattening the
        independent action heads over ``T*B`` is exact, while the equivalent
        ``nn.LSTM`` kernel avoids launching one ``LSTMCell`` graph per frame.
        """

        if time_steps <= 0 or batch.batch_size % time_steps:
            raise ValueError("encoded action sequence has invalid T/B dimensions")
        batch_size = batch.batch_size // time_steps
        if tuple(encoded.scene_state.shape[:1]) != (batch.batch_size,):
            raise ValueError("encoded action sequence changed flattened rows")
        if tuple(episode_start.shape) != (time_steps, batch_size) or (episode_start.dtype != torch.bool):
            raise ValueError("encoded episode_start must be bool [T,B]")
        if conditioned_gate_mask is not None and (
            conditioned_gate_mask.dtype != torch.bool or tuple(conditioned_gate_mask.shape) != (time_steps, batch_size)
        ):
            raise ValueError("conditioned gate mask must be bool [T,B]")
        expected_state = (batch_size, self.config.lstm_hidden_dim)
        if tuple(state.hidden.shape) != expected_state or tuple(state.cell.shape) != (expected_state):
            raise ValueError("encoded action sequence state has the wrong shape")
        if validate and time_steps > 1 and torch.any(episode_start[1:]):
            raise ValueError("fused PPO sequence cannot contain mid-lane resets")

        core_input = self._core_input(encoded).reshape(time_steps, batch_size, -1)
        parameters = self.lstm_core.sequence_weights()
        if training_core.training_ops is not None:
            recurrent, final_hidden, final_cell = training_core.training_ops.recurrent_sequence(
                core_input, state.hidden, state.cell, episode_start[0], parameters, self.training,
            )
        else:
            keep = (~episode_start[0]).unsqueeze(-1).to(state.hidden.dtype)
            hidden = (state.hidden * keep).unsqueeze(0)
            cell = (state.cell * keep).unsqueeze(0)
            recurrent, final_hidden, final_cell = torch._VF.lstm(  # type: ignore[attr-defined]
                core_input, (hidden, cell), parameters, True, 1, 0.0, self.training, False, False,
            )
        recurrent_flat = recurrent.flatten(0, 1)
        # The decoder needs each hidden state, but never the intermediate cell states.
        priv_vec = (
            self._critic_priv_vec(critic_priv, batch.batch_size, batch.match_scalars.device)
            if self.config.critic_privileged
            else None
        )
        context = self._policy_context(
            encoded, recurrent_flat, torch.zeros_like(recurrent_flat),
            critic_priv_vec=priv_vec,
        )
        actual_gate_temperature = self.ppo_gate_temperature if gate_temperature is None else gate_temperature
        actual_action_temperature = self.ppo_action_temperature if action_temperature is None else action_temperature
        actual_continue_temperature = (
            self.ppo_continue_temperature if continue_temperature is None else continue_temperature
        )
        evaluated = self._evaluate_sparse_forced_actions(
            batch,
            context,
            actions,
            gate_temperature=actual_gate_temperature,
            action_temperature=actual_action_temperature,
            continue_temperature=actual_continue_temperature,
            conditioned_gate_mask=(None if conditioned_gate_mask is None else conditioned_gate_mask.flatten()),
            return_log_prob_components=return_log_prob_components,
            return_target_log_probs=return_target_log_probs,
            validate=validate,
            action_mix=(self.ppo_action_mix if action_mix is None else action_mix),
        )
        evaluated_log_prob, evaluated_entropy = evaluated[:2]
        shape = (time_steps, batch_size)
        result = [
            evaluated_log_prob.reshape(shape),
            evaluated_entropy.reshape(shape),
            context.value.reshape(shape),
            RecurrentPolicyStateV4(hidden=final_hidden[0], cell=final_cell[0]),
            context.win_value.reshape(shape),
        ]
        cursor = 2
        if return_log_prob_components:
            result.append(evaluated[cursor].reshape(*shape, 5))
            cursor += 1
        if return_target_log_probs:
            result.append(
                evaluated[cursor].reshape(
                    time_steps, batch_size, self.config.max_micro_actions, -1))
        return tuple(result)
