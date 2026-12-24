"""速猪纯神经策略。事件策略和局势网络共同学习时机、选牌和落点。"""
import torch
from torch import nn
from torch.nn import functional as F

from . import tactics
from .model import D
from .training_core import ops

RECIPE = {"version": 4, "board": tactics.BOARD, "past_windows": 12, "windows": 1, "prior_decay": 0., "lr": .0003}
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

    def score(self, heads, parts, board, elixir, cards, played, cells, legal, weights):
        logits, h, u, previous = parts
        scores, gate, value, z = self(board, elixir, h, logits)
        gate = gate + heads.gate(torch.cat((h, elixir), 1)).squeeze(1)
        value = value + heads.value(h).squeeze(1)
        logp = F.logsigmoid(torch.where(cards != 0, gate, -gate))
        if played.numel():
            chosen = cards[played]
            prior = None if previous is None else previous[played]
            grid = self.grid(z[played], u[played], prior, chosen, legal, weights)
            extra = (scores[played].log_softmax(1).gather(1, chosen[:, None])
                     + grid.log_softmax(1).gather(1, cells[:, None]))
            logp = logp.index_add(0, played, extra[:, 0])
        return logp, value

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

    def context(self, board, elixir, h, *, condition=None):
        clock = torch.cat((board[:, :1] / 6000., torch.log1p(board[:, 1:2].float()) / 5.), 1)
        if self.events is not None:
            recent = board[:, tactics.BOARD:]
            elapsed = (board[:, :1] / 20. - recent[:, 8:]).clamp_min(0.)
            h = torch.cat((self.events(recent[:, :8].long()).flatten(1), torch.log1p(elapsed)), 1)
        scout = self.scout(torch.cat((h, clock), 1))
        estimate = self.predict(scout).view(-1, 7, 124)
        probabilities = estimate.softmax(-1)
        if condition is not None:
            probabilities = condition(probabilities)
        belief = self.belief(probabilities.flatten(1))
        hand = self.hand(board[:, 2:6].long()).sum(1)
        hp, forces = board[:, 6:12].float(), board[:, 18:tactics.BOARD].float()
        z = self.encode(torch.cat((clock, elixir, hand, hp / 4000., hp / board[:, 12:18].clamp_min(1),
                                   torch.log1p(forces[:, ::2]), torch.log1p(forces[:, 1::2] / 1000.), scout, belief), 1))
        return z, estimate

    def forward(self, board, elixir, h, logits, *, condition=None):
        z, _ = self.context(board, elixir, h, condition=condition)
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
            logits = logits + ops().placement(u, previous, cards, legal, weights)
        return logits.masked_fill(~legal, -torch.inf)


def require_learned(state):
    recipe = state.get("metrics", {}).get("train_recipe", {})
    if any(key in source for source in (state, recipe) for key in ("hog26_prior", "hog26_prior_applied")):
        raise ValueError("不能使用旧人工校准权重")
    config = state.get("hog26_tactics")
    if config != recipe.get("hog26_tactics"):
        raise ValueError("局势头与训练记录不一致")
    if config is not None:
        if "native_wins" in config:
            raise ValueError("不能继承旧人工策略蒸馏的动作头")
        if config.get("recipe") != RECIPE or not ("direct_parent" in config or "champion" in config):
            raise ValueError("不接受由搜索参数初始化的旧动作头")
        tactics.verify(state, state["metrics"])


def eligible_opponent(state):
    """历史排名也要按权重复查，不能临时为冻结对手补一个未训练的门。"""
    if not {"gate.weight", "gate.bias"}.issubset(state.get("rl_heads", {})):
        return False
    try:
        require_learned(state)
    except ValueError:
        return False
    return True


def frozen(run, cards, tags, partitions, device):
    from . import duel, train
    from . import reinforcement as rl

    train.verify_partitions(run, tags, partitions)
    train.verify_selection(run)
    state, sha = train.load_checkpoint(run, cards)
    require_learned(state)
    if "rl_heads" not in state or not state["metrics"]["train_recipe"].get("hog26_only"):
        raise ValueError("冻结对手必须是已训练出牌门的自训速猪专精模型")
    model = train.Policy.from_weights(state["weights"]).to(device).eval().requires_grad_(False)
    heads = rl.restore(state).to(device).eval().requires_grad_(False)
    return duel.Entrant(model, heads, {"role": "baseline", "sha256": sha, "path": str(run.resolve())})


def initialize(heads, parent, sha, opponent_sha):
    require_learned(parent)
    config = {
        "recipe": RECIPE, "start": 0., "units": [], "direct_parent": sha, "baseline": opponent_sha,
        "towers": True, "sequence": True,
    }
    if "hog26_tactics" in parent:
        heads.tactics.requires_grad_(True)
        if "champion" in parent["hog26_tactics"]:
            config["champion"] = parent["hog26_tactics"]["champion"]
    else:
        heads.tactics = NeuralTactics(towers=True, sequence=True, champion=True).to(heads.gate.weight)
    return config
