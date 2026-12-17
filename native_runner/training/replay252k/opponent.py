"""移动端控制第二方，第一方的公开账本和未来动作仅作训练标签。"""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from native_runner.battle_env import ELIXIR_SEGMENTS, TICK_MS
from native_runner.royaleapi_replay import resolve_native_card

from .model import D, cycle_indices
from .training_core import ops

HORIZONS = (20, 60, 120)
VOCAB = 124
RECENT = 4
STATE_WIDTH = 1 + RECENT * VOCAB
FORECAST_WIDTH = len(HORIZONS) * VOCAB
TIMING_WIDTH = len(HORIZONS) + 1
COST_SHA = "065d8e0a8e6885878df61cd305f91124629be7dde8a2e190be79cb93b6406d62"
LEGACY_RECIPE = {
    "version": 1,
    "cost_sha256": COST_SHA,
    "segments": ELIXIR_SEGMENTS,
    "tick_ms": TICK_MS,
    "horizons": HORIZONS,
    "weights": (0.04, 0.04, 0.08),
}


V2_RECIPE = dict(LEGACY_RECIPE, version=2, residual_scale=0.2)
RECIPE = dict(V2_RECIPE, version=3, history_events=12, temporal_lr=0.004, resume_lr=0.0001)
RECIPES = (LEGACY_RECIPE, V2_RECIPE, RECIPE)


def joint_forecast(timing, cards):
    """首牌落在三个互斥区间或六秒内未出。累积区间概率得到各窗口的联合分布。"""
    mass = timing.float().softmax(-1)
    by_card = cards.float().softmax(-1) * mass[..., :3, None]
    play = by_card.cumsum(-2)
    wait = mass[..., 1:].flip(-1).cumsum(-1).flip(-1).unsqueeze(-1)
    # 普通牌编号从 2 开始，技能不作为首牌候选。
    return torch.cat((wait, torch.zeros_like(wait), play), -1).clamp_min(1e-30).log()


def costs_for(cards):
    raw = (Path(__file__).resolve().parents[2] / "data/competitive_intl/card_costs.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != COST_SHA or len(cards) != 123 or cards[0] != "<技能>":
        raise ValueError("对手训练费用表或词表不匹配")
    costs = json.loads(raw)
    values = [0.0, 0.0] + [costs[str(resolve_native_card(key).card_id)] for key in cards[1:]]
    if not all(0 < cost <= 10 for cost in values[2:]):
        raise ValueError("普通牌费用异常")
    return torch.tensor(values, dtype=torch.float32)


class TemporalReadout(nn.Module):
    """从连续的因果编码中学习对手状态。只向左填充，不读取目标、牌序标签或未来事件。"""

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(D, D)
        self.history = nn.Conv1d(D, 512, RECIPE["history_events"])
        self.output = nn.Linear(512, STATE_WIDTH + TIMING_WIDTH)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, hidden):
        x = F.silu(self.input(hidden)).transpose(1, 2)
        window = F.pad(x, (self.history.kernel_size[0] - 1, 0))
        return self.output(F.silu(self.history(window).transpose(1, 2)))


class OpponentTasks(nn.Module):
    def __init__(self, cards, *, legacy=False, temporal=True):
        super().__init__()
        self.register_buffer("costs", costs_for(cards), persistent=False)
        self.register_buffer("windows", torch.tensor(HORIZONS), persistent=False)
        self.collector, self.golem, self.mirror, self.empress = (
            cards.index(key) + 1 for key in ("elixir-collector", "elixir-golem", "mirror", "spirit-empress")
        )
        self.readout = nn.Linear(D, STATE_WIDTH + FORECAST_WIDTH)
        self.refinement = None
        self.temporal = None
        if not legacy:
            self.upgrade(temporal=temporal)

    def upgrade(self, *, temporal=True):
        if self.refinement is None:
            self.refinement = nn.Sequential(
                nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, STATE_WIDTH + TIMING_WIDTH)
            )
            nn.init.zeros_(self.refinement[-1].weight)
            nn.init.zeros_(self.refinement[-1].bias)
        if temporal and self.temporal is None:
            # 不让新增辅助头的随机初始化改变 PPO 采集和换边对照的随机流。
            with torch.random.fork_rng(devices=[]):
                self.temporal = TemporalReadout()

    def card_prior(self, hidden, history, policy, enemy_ages=None):
        # 固定查询对手。不能用主策略下一事件的行动方、牌或轮转索引。
        side = torch.ones_like(history[..., 0])
        ages = cycle_indices(history, side) if enemy_ages is None else enemy_ages
        prior = policy.card_scores(hidden + policy.s(side), ages)[..., 2:]
        return prior.unsqueeze(-2)

    @torch.no_grad()
    def targets(self, batch):
        intervals = [t for start, end, _ in ELIXIR_SEGMENTS for t in (start, -1 if end is None else end)]
        rates = [10.0 * TICK_MS / duration for _, _, duration in ELIXIR_SEGMENTS]
        special = [self.collector, self.golem, self.mirror, self.empress]
        return ops().opponent_targets(batch, self.costs, self.windows, special, intervals, rates)

    def forward(self, hidden, batch, policy=None, *, enemy_ages=None, selected=None):
        mana, recent, future = self.targets(batch)
        if selected is not None:
            mana = mana.masked_fill(~selected[:, :1], -1)
            recent = recent.masked_fill(~selected[:, None, 1:2], -1)
            future = future.masked_fill(~selected[:, None, 2:5], -1)
        if self.training and self.refinement is not None:
            side = batch[:, :-1, 0]
            if enemy_ages is None:
                enemy_ages = cycle_indices(batch[:, :-1, :2], torch.ones_like(side))
            return ops().opponent_loss(
                hidden, side, enemy_ages, mana, recent, future, dict(policy.named_parameters()),
                dict(self.named_parameters()), RECIPE["weights"], RECIPE["residual_scale"],
            )
        output = self.readout(hidden)
        labels = torch.cat((recent, future), -1)
        if self.refinement is None:
            estimate = 10 * output[..., 0].float().sigmoid()
            scores = output[..., 1:].reshape(*estimate.shape, RECENT + len(HORIZONS), VOCAB)
            ce = F.cross_entropy(scores.reshape(-1, VOCAB), labels.flatten(), ignore_index=-1, reduction="none")
            ce = ce.view_as(labels)
        else:
            state, adjustment = output.split((STATE_WIDTH, FORECAST_WIDTH), -1)
            residual = self.refinement(hidden)
            if self.temporal is not None:
                residual = residual + self.temporal(hidden)
            delta, timing = residual.split((STATE_WIDTH, TIMING_WIDTH), -1)
            state = state + delta
            estimate = 10 * state[..., 0].float().sigmoid()
            memory = state[..., 1:].reshape(*estimate.shape, RECENT, VOCAB)
            corrections = adjustment.reshape(*estimate.shape, len(HORIZONS), VOCAB)[..., 2:]
            prior = self.card_prior(hidden, batch[:, :-1, :2], policy, enemy_ages)
            joint = joint_forecast(timing, prior + RECIPE["residual_scale"] * corrections)
            recall = F.cross_entropy(memory.reshape(-1, VOCAB), recent.flatten(), ignore_index=-1, reduction="none")
            nll = F.nll_loss(joint.reshape(-1, VOCAB), future.flatten(), ignore_index=-1, reduction="none")
            ce = torch.cat((recall.view_as(recent), nll.view_as(future)), -1)
            if not self.training:
                scores = torch.cat((memory, joint), -2)
        valid = mana >= 0
        errors = F.smooth_l1_loss(estimate, mana, reduction="none") * valid
        sums = torch.stack((errors.sum(), ce[..., :RECENT].sum(), ce[..., RECENT:].sum()))
        counts = torch.stack((valid.sum(), (recent >= 0).sum(), (future >= 0).sum()))
        losses = sums / counts.clamp_min(1)
        loss = sum(weight * term for weight, term in zip(RECIPE["weights"], losses.unbind()))
        stats = torch.stack((sums.detach(), counts))
        if self.training:
            return loss, stats
        hit = scores.argmax(-1) == labels
        metrics = [(estimate - mana).abs().masked_fill(~valid, 0).sum(), hit[..., :RECENT].sum()]
        for j in range(len(HORIZONS)):
            played = future[..., j] > 0
            correct = hit[..., j + RECENT]
            metrics.extend(((future[..., j] >= 0).sum(), correct.sum(), played.sum(), (correct & played).sum()))
        if self.refinement is not None:
            metrics.extend(forecast_diagnostics(joint, future))
        return stats, torch.stack(metrics)


def forecast_diagnostics(log_probs, future):
    """把时间概率误差与真实出牌窗口的牌种排序分开统计。"""
    played = future >= 2
    prob = 1 - log_probs[..., 0].exp()
    brier = ((prob - played.float()).square() * (future >= 0)).sum((0, 1))
    hits = ((log_probs[..., 2:].argmax(-1) + 2 == future) & played).sum((0, 1))
    return (*brier.unbind(), *hits.unbind())


def report(stats, metrics=None, *, forecast_counts=None):
    sums, counts = stats.tolist()
    if min(counts) <= 0 or not torch.isfinite(stats).all():
        raise ValueError("本轮圣水、记牌或预判监督缺失或异常")
    result = {
        name: {"labels": int(n), "loss": value / n}
        for name, value, n in zip(("elixir_upper", "recent_four", "forecast"), sums, counts)
    }
    if forecast_counts is not None:
        for ticks, number in zip(HORIZONS, forecast_counts.tolist(), strict=True):
            result["forecast"][f"{ticks // 20}s"] = dict(labels=number)
    if metrics is not None:
        error, hits, *windows = metrics.tolist()
        result["elixir_upper"]["mae"] = error / counts[0]
        result["recent_four"]["accuracy"] = hits / counts[1]
        for i, ticks in enumerate(HORIZONS):
            n, correct, plays, exact = windows[4 * i : 4 * i + 4]
            result["forecast"][f"{ticks // 20}s"] = dict(
                labels=int(n), accuracy=correct / n if n else None,
                plays=int(plays), play_accuracy=exact / plays if plays else None,
            )
            if len(windows) == 18:
                result["forecast"][f"{ticks // 20}s"].update(
                    timing_brier=windows[12 + i] / n if n else None,
                    conditional_card_accuracy=windows[15 + i] / plays if plays else None,
                )
    return result
