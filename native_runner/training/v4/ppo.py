"""Recurrent rollout storage and optimizer configuration for policy V4."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
import torch
from torch import Tensor

from .learning import generalized_advantage_estimate
from .tensors import ActionSequenceV4, CardSetV4, GATE_ACT, RecurrentPolicyStateV4, UniversalSemanticBatchV4


def _time_batch(value: Tensor, shape: tuple[int, int], label: str) -> None:
    if tuple(value.shape) != shape:
        raise ValueError(f"{label} must have shape [T,B]")


@dataclass(slots=True)
class StoredRolloutV4:
    """On-policy data retained for repeated PPO epochs.

    Observations are materialized once at collection time.  PPO minibatches
    never rerun the battle engine, and minibatching selects whole recurrent
    lanes rather than shuffled frames.
    """

    observations: tuple[UniversalSemanticBatchV4, ...]
    actions: tuple[ActionSequenceV4, ...]
    episode_start: Tensor
    valid_mask: Tensor
    behavior_log_prob: Tensor
    behavior_value: Tensor
    next_value: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    initial_state: RecurrentPolicyStateV4
    gate_temperature: float
    action_temperature: float
    continue_temperature: float
    policy_state_id: str
    forced_gate_mask: Tensor | None = None
    action_mix: float = 0.0
    # [B] 各 lane 终局胜负（UPGO 掩码）；None=未填充
    # Placement-search метки (daybreak actors' 'search'): записи
    # {t, b, step, slot, cells[K], scores[K]} — cells[0]=сэмплированная
    # клетка, дальше top-k кандидаты; собираются worker'ом во время
    # сбора, потребляются search_loss'ом при update.
    search_labels: tuple[dict[str, object], ...] | None = None
    episode_win: Tensor | None = None
    # [B] 各 lane 终局带符号结果 ∈[-1,1]（result_by_owner）——
    # daybreak 双通道优势的 outcome 通道；None=未填充。
    episode_result: Tensor | None = None
    # [T,B] 行为 win 头 logit（critic 双头：结局通道基线
    # v_win=tanh(w/2)）；None=无双头（旧 rollout/未开 critic_privileged）
    # → outcome 通道退化为纯奖励迹。
    behavior_win_value: Tensor | None = None
    next_win_value: Tensor | None = None
    # [T] 批评家特权输入=对座 lane 的 own_cards（收集期按成对行
    # index_select 固化，lane 选择后仍正确）；None → 全零特权向量。
    critic_priv: tuple[CardSetV4, ...] | None = None

    @property
    def time_steps(self) -> int:
        return len(self.observations)

    @property
    def batch_size(self) -> int:
        return self.observations[0].batch_size if self.observations else 0

    def validate(self) -> None:
        time_steps = self.time_steps
        if time_steps == 0 or len(self.actions) != time_steps:
            raise ValueError("rollout observations/actions need equal nonzero length")
        batch_size = self.batch_size
        if any(item.batch_size != batch_size for item in self.observations):
            raise ValueError("rollout observation batch size changed over time")
        shape = (time_steps, batch_size)
        for value, label in (
            (self.episode_start, "episode_start"),
            (self.valid_mask, "valid_mask"),
            (self.terminated, "terminated"),
            (self.truncated, "truncated"),
        ):
            _time_batch(value, shape, label)
            if value.dtype != torch.bool:
                raise ValueError(f"{label} must be boolean")
        if self.episode_win is not None:
            if self.episode_win.dtype != torch.bool or tuple(self.episode_win.shape) != (batch_size,):
                raise ValueError("episode_win must be boolean [B]")
        if self.episode_result is not None:
            if not self.episode_result.is_floating_point() or tuple(self.episode_result.shape) != (batch_size,):
                raise ValueError("episode_result must be float [B]")
            if torch.any(self.episode_result.abs() > 1.0):
                raise ValueError("episode_result must lie in [-1,1]")
        for value, label in (
            (self.behavior_win_value, "behavior_win_value"),
            (self.next_win_value, "next_win_value"),
        ):
            if value is not None:
                _time_batch(value, shape, label)
                if not value.is_floating_point() or not torch.isfinite(value).all():
                    raise ValueError(f"{label} must be finite floating point")
        if (self.behavior_win_value is None) != (self.next_win_value is None):
            raise ValueError("win value fields must be recorded together")
        if self.critic_priv is not None:
            if len(self.critic_priv) != time_steps:
                raise ValueError("critic_priv must have one CardSetV4 per step")
            if any(item.mask.shape[0] != batch_size for item in self.critic_priv):
                raise ValueError("critic_priv batch size changed over time")
        if self.forced_gate_mask is not None:
            _time_batch(self.forced_gate_mask, shape, "forced_gate_mask")
            if self.forced_gate_mask.dtype != torch.bool:
                raise ValueError("forced_gate_mask must be boolean")
            if torch.any(self.forced_gate_mask & ~self.valid_mask):
                raise ValueError("forced gate rows must be valid transitions")
            for step, action in enumerate(self.actions):
                if torch.any(self.forced_gate_mask[step] & (action.gate.to(self.forced_gate_mask.device) != GATE_ACT)):
                    raise ValueError("forced gate rows must contain ACT actions")
        for value, label in (
            (self.behavior_log_prob, "behavior_log_prob"),
            (self.behavior_value, "behavior_value"),
            (self.next_value, "next_value"),
            (self.rewards, "rewards"),
        ):
            _time_batch(value, shape, label)
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{label} must be finite floating point")
        if torch.any(self.terminated & self.truncated):
            raise ValueError("rollout transition cannot terminate and truncate")
        if (
            self.initial_state.hidden.ndim != 2
            or self.initial_state.hidden.shape[0] != batch_size
            or tuple(self.initial_state.cell.shape) != tuple(self.initial_state.hidden.shape)
        ):
            raise ValueError("rollout initial recurrent state has the wrong shape")
        if not self.policy_state_id:
            raise ValueError("rollout must bind the behavior policy state")
        for value, label in (
            (self.gate_temperature, "gate temperature"),
            (self.action_temperature, "action temperature"),
            (self.continue_temperature, "continue temperature"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"rollout {label} must be finite and positive")

    def select_lanes(self, indices: Tensor) -> "StoredRolloutV4":
        if indices.ndim != 1 or indices.dtype != torch.long:
            raise ValueError("rollout lane indices must be long [N]")

        def select_time(value: Tensor) -> Tensor:
            return value.index_select(1, indices.to(value.device))

        lane_pos = {int(old): pos for pos, old in enumerate(indices.tolist())}
        remapped_labels = (
            None if self.search_labels is None else tuple(
                {**entry, "b": lane_pos[int(entry["b"])]}
                for entry in self.search_labels
                if int(entry["b"]) in lane_pos
            )
        )

        return replace(
            self,
            search_labels=remapped_labels,
            observations=tuple(item.index_select(indices.to(item.match_scalars.device)) for item in self.observations),
            actions=tuple(item.index_select(indices.to(item.gate.device)) for item in self.actions),
            initial_state=self.initial_state.index_select(indices.to(self.initial_state.hidden.device)),
            episode_win=(None if self.episode_win is None
                         else self.episode_win.index_select(0, indices.to(self.episode_win.device))),
            episode_result=(None if self.episode_result is None
                            else self.episode_result.index_select(0, indices.to(self.episode_result.device))),
            critic_priv=(None if self.critic_priv is None
                         else tuple(
                             item.index_select(indices.to(item.mask.device)) for item in self.critic_priv
                         )),
            **{
                name: select_time(value)
                for name, value in ((item.name, getattr(self, item.name)) for item in fields(self))
                if isinstance(value, Tensor) and name not in ("episode_win", "episode_result")
            },
        )

    def advantages_and_returns(
        self, *, gamma: float, gae_lambda: float, outcome_gamma: float = 1.0, upgo: float = 0.0
    ) -> tuple[Tensor, Tensor]:
        self.validate()
        if self.episode_result is not None:
            # daybreak critic_targets 的单头近似：优势分两条通道——
            #  结局 r_win（仅终步 ±result）按 outcome_gamma=1.0 不计折旧
            #  传回每步决策（纯奖励迹，基线由 shaping 通道的价值项承载）；
            #  shaping/小项 r_short 连同 γ·V'−V 价值项仍按 PPO gamma 折。
            #  GAE 对奖励仿射：两条 GAE 直接相加会双计价值项——故把
            #  价值项整体挂进 shaping 通道，outcome 通道走纯回传。
            #  outcome_gamma==gamma 时与原单通道式严格相等。
            r_win = torch.where(
                self.terminated,
                self.episode_result.to(self.rewards.dtype).unsqueeze(0).expand_as(self.rewards),
                torch.zeros_like(self.rewards),
            )
            r_short = self.rewards - r_win
            if self.behavior_win_value is not None and self.next_win_value is not None:
                # daybreak critic_targets 完整形态：结局通道用独立基线
                # v_win=tanh(w/2)（win 头由 BCE 训练），δ=r+γo·v'−v。
                v_win = torch.tanh(self.behavior_win_value / 2.0).to(self.rewards.dtype)
                v_win_next = torch.tanh(self.next_win_value / 2.0).to(self.rewards.dtype)
                a_win, _ = generalized_advantage_estimate(
                    r_win, v_win, v_win_next, self.terminated, self.truncated,
                    gamma=outcome_gamma, gae_lambda=gae_lambda,
                )
            else:
                zeros = torch.zeros_like(self.behavior_value)
                a_win, _ = generalized_advantage_estimate(
                    r_win, zeros, zeros, self.terminated, self.truncated,
                    gamma=outcome_gamma, gae_lambda=gae_lambda,
                )
            a_short, _ = generalized_advantage_estimate(
                r_short, self.behavior_value, self.next_value, self.terminated, self.truncated,
                gamma=gamma, gae_lambda=gae_lambda,
            )
            advantage = a_win + a_short
            returns = advantage + self.behavior_value
        else:
            advantage, returns = generalized_advantage_estimate(
                self.rewards,
                self.behavior_value,
                self.next_value,
                self.terminated,
                self.truncated,
                gamma=gamma,
                gae_lambda=gae_lambda,
            )
        # daybreak UPGO（AlphaStar）：只对胜局 lane 追加一步 TD 残差项
        # δ_t = r + γ·V' - V——胜出动作/推进被额外强化，败局 lane 不变。
        if upgo and self.episode_win is not None:
            win = self.episode_win.to(advantage.dtype).unsqueeze(0)
            delta = self.rewards + float(gamma) * (~self.terminated).to(self.rewards.dtype) \
                * self.next_value - self.behavior_value
            advantage = advantage + float(upgo) * win * delta
        return advantage, returns


@dataclass(frozen=True, slots=True)
class PPOConfigV4:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_clip_range: float | None = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float | None = 1.0
    target_kl: float | None = None
    upgo: float = 0.0
    # daybreak 双通道优势的 outcome 折旧（他恒 1.0——结局不计折旧
    # 回传每步决策；shaping 通道仍按 gamma 折）。
    outcome_gamma: float = 1.0
    # daybreak critic win 头 BCE 损失系数（同 value_coefficient 量级；
    # 0=关掉 win 头监督仍可用其前向基线）。
    win_value_coefficient: float = 0.5
    # daybreak KL 锚点系数：kl_coef·KL(learner‖reference)，
    # reference=冻结 IL/冠军策略，同温度同混合打分。
    kl_reference_coefficient: float = 0.0
    # daybreak search_* (ppo.py): вес, температура softmax(scores/τ) и
    # порог spread для search_loss по меткам placement search.
    search_coef: float = 0.0
    search_tau: float = 0.05
    search_margin: float = 0.02

    def __post_init__(self) -> None:
        bounded = ((self.gamma, "gamma"), (self.gae_lambda, "gae_lambda"))
        for value, label in bounded:
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"PPO {label} must be in [0,1]")
        if not math.isfinite(self.clip_range) or self.clip_range <= 0.0:
            raise ValueError("PPO clip_range must be positive")
        if self.value_clip_range is not None and (
            not math.isfinite(self.value_clip_range) or self.value_clip_range <= 0.0
        ):
            raise ValueError("PPO value_clip_range must be positive or None")
        if any(
            not math.isfinite(value) or value < 0.0
            for value in (self.value_coefficient, self.entropy_coefficient, self.win_value_coefficient)
        ):
            raise ValueError("PPO loss coefficients must be non-negative")
        if self.target_kl is not None and (not math.isfinite(self.target_kl) or self.target_kl <= 0.0):
            raise ValueError("PPO target_kl must be positive or None")
        if not math.isfinite(self.outcome_gamma) or not 0.0 <= self.outcome_gamma <= 1.0:
            raise ValueError("PPO outcome_gamma must be in [0,1]")
