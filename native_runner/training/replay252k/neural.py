"""速猪纯神经策略。旧模型仅提供共享历史编码器和训练对手，所有动作头重新学习。"""
import torch
from torch import nn

from . import tactics
from .model import D

RECIPE = dict(version=4, board=tactics.BOARD, past_windows=12, windows=1, prior_decay=0., lr=.0003)
BASELINE = "cfb11873b38187506c9f4c07383cd2554ace171f18487f262d6eb51367115022"
CLEAN = "851bf35ca14713f3a9a31fc6413e0c82496daa7697979208ac05c4e37cce207e"


def public_events(history, lane, position):
    """每个决策只读取其因果前缀内最近八条对手普通出牌及时间，未见填零。"""
    index = torch.arange(history.shape[1], device=history.device)
    opponent = (history[:, :, 1] == 1) & (history[:, :, 0] >= 2)
    last = torch.where(opponent, index, 0).cummax(1).values
    pos = position.long()
    order = []
    for _ in range(8):
        prev = last[lane, pos]
        order.append(prev)
        pos = (prev - 1).clamp_min(0)
    events = history[lane[:, None], torch.stack(order, 1)]
    return torch.cat((events[:, :, 0], events[:, :, 3]), 1)


class Towers(nn.Module):
    """按同一编码器读取六座塔，结合可出牌集合产生局势向量。"""
    def __init__(self):
        super().__init__()
        self.life = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 8))
        self.fuse = nn.Sequential(nn.Linear(6 * 8 + 124, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())

    def forward(self, board, available):
        hp = board[:, 6:12].float()
        features = torch.stack((hp / board[:, 12:18].clamp_min(1), torch.log1p(hp), (1. + hp).reciprocal()), -1)
        return self.fuse(torch.cat((self.life(features).flatten(1), available.float()), 1))


class NeuralTactics(nn.Module):
    """可见牌序和时钟产生对手表征，供选牌、等待、落点与价值共同使用。"""
    score = tactics.Tactics.score

    def __init__(self, *, towers=False, sequence=False, champion=False):
        super().__init__()
        self.towers = Towers() if towers else None
        self.hand = nn.Embedding(124, 16, padding_idx=0)
        self.events = nn.Embedding(124, 16, padding_idx=0) if sequence else None
        if sequence:
            self.scout = nn.Sequential(nn.Linear(8 * 17 + 2, 256), nn.LayerNorm(256), nn.SiLU(),
                                       nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU())
        else:
            self.scout = nn.Sequential(nn.Linear(D + 2, 128), nn.LayerNorm(128), nn.SiLU())
        self.predict = nn.Linear(128, 7 * 124)
        self.belief = nn.Linear(7 * 124, 32)
        self.encode = nn.Sequential(nn.Linear(3 + 16 + 12 + 64 + 128 + 32, 128), nn.LayerNorm(128), nn.SiLU(),
                                    nn.Linear(128, 64), nn.SiLU())
        self.action = nn.Linear(64, 126)
        self.card = nn.Embedding(124, 32)
        self.place = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 576))
        self.spatial = nn.Embedding(124, 576)
        for layer in (self.action, self.place[-1], self.spatial):
            nn.init.zeros_(layer.weight)
            if hasattr(layer, "bias"):
                nn.init.zeros_(layer.bias)

        self.pace = None
        if champion:
            self.enable_champion()

    @torch.no_grad()
    def enable_champion(self):
        """移除搜索形成的选牌与单格偏好。历史策略提供初始分布，局势残差由原生对战学习。"""
        if self.pace is not None:
            raise ValueError("不能重复初始化终极冠军动作头")
        self.pace = nn.Sequential(nn.Linear(D+2, 96), nn.SiLU(), nn.Linear(96, 1)).to(self.action.weight)
        self.board_norm = nn.LayerNorm(64).to(self.action.weight)
        self.action.weight.zero_()
        self.action.bias.zero_()
        self.spatial.weight.zero_()
        self.place[-1].weight.zero_()
        self.place[-1].bias.zero_()

    def timing(self, h, now, elapsed):
        clock = torch.stack((now / 6000., torch.log1p(elapsed.float()) / 5.), 1)
        return self.pace(torch.cat((h, clock), 1)).squeeze(1)

    def freeze_scout(self):
        if self.events is not None:
            for layer in (self.events, self.scout, self.predict):
                layer.requires_grad_(False)

    def context(self, board, elixir, h):
        clock = torch.cat((board[:, :1] / 6000., torch.log1p(board[:, 1:2].float()) / 5.), 1)
        if self.events is not None:
            recent = board[:, tactics.BOARD:]
            elapsed = (board[:, :1] / 20. - recent[:, 8:]).clamp_min(0.)
            h = torch.cat((self.events(recent[:, :8].long()).flatten(1), torch.log1p(elapsed)), 1)
        scout = self.scout(torch.cat((h, clock), 1))
        estimate = self.predict(scout).view(-1, 7, 124)
        belief = self.belief(estimate.softmax(-1).flatten(1))
        hand = self.hand(board[:, 2:6].long()).sum(1)
        hp, forces = board[:, 6:12].float(), board[:, 18:tactics.BOARD].float()
        z = self.encode(torch.cat((clock, elixir, hand, hp / 4000., hp / board[:, 12:18].clamp_min(1),
                                   torch.log1p(forces[:, ::2]), torch.log1p(forces[:, 1::2] / 1000.), scout, belief), 1))
        return z, estimate

    def forward(self, board, elixir, h, logits):
        z, _ = self.context(board, elixir, h)
        if self.towers is not None:
            z = z + self.towers(board, ~logits.isneginf())
        if self.pace is not None:
            z = self.board_norm(z)
            output = self.action(z)
            return (logits + output[:, 2:], output[:, 0] + self.timing(h, board[:, 0], board[:, 1]),
                    output[:, 1], z)
        output = self.action(z)
        scores = output[:, 2:].masked_fill(logits.isneginf(), -torch.inf)
        return scores, output[:, 0], output[:, 1], z

    def grid(self, z, u, previous, cards, legal, weights):
        logits = self.spatial(cards) + self.place(torch.cat((z, self.card(cards)), 1))
        if self.pace is not None:
            logits = logits + tactics.ops().placement(u, previous, cards, legal, weights)
        return logits.masked_fill(~legal, -torch.inf)


@torch.no_grad()
def reset(model, heads, parent, clean):
    """恢复人工校准前的输出、投影及偏置。训练过的共享编码器保持不变。"""
    if "hog26_prior" in clean or clean["cards"] != parent["cards"]:
        raise ValueError("校准前权重或词表不匹配")
    for name, layer in (("card.2", model.card[2]), ("other.0", model.other[0]), ("other.2", model.other[2])):
        for key, param in layer.named_parameters():
            param.copy_(clean["weights"][name + "." + key])
    for param in heads.gate.parameters():
        param.zero_()
    heads.tactics = NeuralTactics().to(heads.gate.weight.device)


def frozen(run, cards, tags, partitions, device):
    from . import train, duel, reinforcement as rl

    train.verify_partitions(run, tags, partitions)
    train.verify_selection(run)
    state, sha = train.load_checkpoint(run, cards)
    if sha != BASELINE:
        raise ValueError("速猪对照权重与冻结基准不符")
    model = train.Policy.from_weights(state["weights"]).to(device).eval().requires_grad_(False)
    heads = rl.restore(state).to(device).eval().requires_grad_(False)
    return duel.Entrant(model, heads, dict(role="baseline", sha256=sha, path=str(run.resolve())))


def initialize(model, heads, parent, sha, clean_run, warm):
    from . import train

    if parent.get("hog26_tactics", {}).get("recipe") == RECIPE:
        if clean_run or warm:
            raise ValueError("纯神经策略续训不能再次清除或覆盖动作头")
        return parent["hog26_tactics"]
    if sha != BASELINE or not clean_run or not warm:
        raise ValueError("首次迁移需要旧最强速猪、校准前权重和离线预训练文件")
    clean, clean_sha = train.load_checkpoint(clean_run, parent["cards"])
    if clean_sha != CLEAN:
        raise ValueError("校准前权重摘要不符")
    reset(model, heads, parent, clean)
    weights = torch.load(warm, map_location="cpu", weights_only=True)
    if (weights["parent"] != sha or weights["clean"] != clean_sha or weights["recipe"] != RECIPE
            or weights["cards"] != parent["cards"] or not weights["examples"]):
        raise ValueError("纯神经策略预训练来源不符")
    sequence = weights.get("sequence", False)
    heads.tactics = NeuralTactics(towers="finish" in weights, sequence=sequence).to(heads.gate.weight.device)
    heads.tactics.freeze_scout()
    heads.tactics.load_state_dict(weights["tactics"])
    heads.gate.load_state_dict(weights["gate"])
    if not all(torch.isfinite(p).all() for p in heads.parameters()):
        raise ValueError("预训练参数非有限")
    return dict(recipe=RECIPE, start=0., units=[], clean=clean_sha, baseline=sha,
                warm_sha256=train.digest(warm), examples=weights["examples"], towers="finish" in weights, sequence=sequence)
