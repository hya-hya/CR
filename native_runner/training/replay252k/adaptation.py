"""纯神经速猪的局势后训练。左右反射仅用于训练，端上使用原始网络。"""
import json
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from . import neural, quality, volume
from .model import prefix_rotation

# 旧的独立强化快照没有常规选轮记录。只认可经同种子换边复测的这一份自训快照。
SNAPSHOT = "f8ec74ceef81199c10d71fa584175439e0abd48b94959c0d01cf197b936849a6"
ORIGIN = "3125e0a56156308b451880d2672972ecfadc07254ca03fc3cae9519f903462e9"
REMATCH = "0062db83dde3b88e9c73ee67bf235f0e9c631199e598d85fcdf720b2b0b22a6d"
RECIPE = dict(version=1, samples=200000, batch=512, reflection=.5, outcome_scale=.8,
              sha256="03dc059952971ada24c85a07392f722a4a8f0a94981a3157397129a5fb510e53",
              place_lr=.0015, action_lr=.00045, context_lr=.00008, gate_anchor=1.)


def snapshot(run, cards, tags, partitions, origin, evidence):
    from . import train, duel, arena_runtime

    if train.digest(evidence / "result.json") != REMATCH or train.digest(run / "best.pt") != SNAPSHOT:
        raise ValueError("历史强化快照或独立评测摘要不符")
    train.verify_selection(origin)
    train.verify_partitions(origin, tags, partitions)
    _, origin_sha = train.load_checkpoint(origin, cards)
    state, sha = train.load_checkpoint(run, cards, verify_report=False)
    neural.require_learned(state)
    report = json.loads((evidence / "result.json").read_text())
    journal = evidence / "games.jsonl"
    if (origin_sha != ORIGIN or state["parent_sha256"] != ORIGIN or report["new"] != sha
            or train.digest(journal) != report["journal"]):
        raise ValueError("历史快照、上游分区或对局记录不一致")
    games = list(map(json.loads, journal.read_text().splitlines()))
    if (len(games) != volume.EVAL_GAMES or len({g["seed"] for g in games}) != volume.EVAL_GAMES // 2
            or duel.summary(games) != report["total"]):
        raise ValueError("历史快照复测场数或结果不符")
    for i, game in enumerate(games):
        if game["hog_owner"] != i % 2 or game["seed"] != games[i ^ 1]["seed"]:
            raise ValueError("历史快照复测未换边")
        arena_runtime.verify_trace(evidence, game)
    return state, sha


def reflect(history, board):
    """历史格子从 1 编号，0 为缺失。保留双方身份，互换边塔与当前、过去的兵力分区。"""
    mirrored = history.clone()
    cell = history[..., 2]
    mirrored[..., 2] = torch.where(cell > 0, cell + 17 - 2 * ((cell-1) % 18), 0)
    result = board.clone()
    result[:, 6:18] = board[:, 6:18].reshape(-1, 4, 3)[:, :, [0, 2, 1]].flatten(1)
    result[:, 18:82] = board[:, 18:82].reshape(-1, 4, 2, 8).flip(2).flatten(1)
    return mirrored, result


@torch.no_grad()
def examples(path, cards, model, rng):
    from . import train

    if train.digest(path) != RECIPE["sha256"]:
        raise ValueError("局势样本来源不符")
    device = next(model.parameters()).device
    with np.load(path) as data:
        if data["cards"].tolist() != cards:
            raise ValueError("局势样本词表不符")
        table = train.pack(data["z"], data["n"], True, device)
        info = torch.as_tensor(data["info"], device=device).long()
        lengths = torch.as_tensor(data["lengths"], dtype=torch.long, device=device)
        if lengths.shape != (len(table),) or not ((lengths >= 0).all() & (lengths.sum() == len(info))):
            raise ValueError("局势样本的轨迹长度与决策表不符")
        lanes = torch.arange(len(table), device=device).repeat_interleave(lengths, output_size=len(info))
        rewards = torch.as_tensor(data["outcomes"], device=device).float()
    history = train.inputs(table, True)
    lane_flip = torch.as_tensor(rng.random(len(table)) < RECIPE["reflection"], device=device)
    alt, board = reflect(history, info[:, 6:])
    history = torch.where(lane_flip[:, None, None], alt, history)
    board = torch.where(lane_flip[lanes, None], board, info[:, 6:])
    pos = info[:, 0]
    # 同拍两方都出牌时，监督可能位于后一行，输入截在双方行动之前。
    col = pos + 1
    col = col + (table[lanes, col, 1] == 1).long()
    label = table[lanes, col]
    if not ((label[:, 1] == 2) & (label[:, 6] == board[:, 0]+1)
            & (label[:, 0:1] == info[:, 2:6]).any(1) & (label[:, 2] > 0)).all():
        raise ValueError("局势与已执行出牌记录不一致")
    cell = label[:, 2].long() - 1
    cell = torch.where(lane_flip[lanes], cell + 17 - 2 * (cell % 18), cell)
    rows = torch.as_tensor(rng.choice(len(lanes), RECIPE["samples"], replace=False), device=device)
    # 冻结回放策略，缓存因果前向。真实出牌仅用于条件落点损失，胜负只作样本权重。
    chunks = []
    for start in range(0, len(history), 64):
        seq = history[start:start+64]
        i = torch.where((lanes >= start) & (lanes < start + len(seq)))[0]
        lane, p = lanes[i]-start, pos[i]
        h = model.encode(seq)[lane, p]
        age, previous = prefix_rotation(seq, 2, with_cells=True)
        card = label[i, 0].long()
        prev = previous[lane, p, card]
        _, scores, _, grid = model.heads(h, torch.full_like(card, 2), card, age[lane, p].long(), prev)
        blocked = torch.ones_like(scores, dtype=torch.bool)
        blocked.scatter_(1, info[i, 2:6], False)
        blocked[:, 0] = True
        events = neural.public_events(seq, lane, p)
        chunks.append((torch.cat((board[i], events), 1), h, scores.masked_fill(blocked, -torch.inf), grid))
    return (tuple(torch.cat(parts)[rows] for parts in zip(*chunks, strict=True)) +
            (info[rows, 1:2]/100000., label[rows, 0].long(), cell[rows], rewards[lanes[rows]]),
            int(lane_flip[lanes[rows]].sum()))


def fit(path, cards, model, heads, seed):
    from copy import deepcopy

    net = heads.tactics
    if not isinstance(net, neural.NeuralTactics) or net.pace is None:
        raise ValueError("局势补训需要完整神经模型")
    frozen = deepcopy(net).eval().requires_grad_(False)
    samples, flipped = examples(path, cards, model, np.random.default_rng([seed, 2601]))
    groups = []
    for key, modules in (("place_lr", (net.place, net.card, net.spatial)), ("action_lr", (net.action,)),
                         ("context_lr", (net.encode, net.towers, net.board_norm))):
        groups.append(dict(params=[p for m in modules for p in m.parameters()], lr=RECIPE[key], peak=RECIPE[key]))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    total = torch.zeros(3, device=samples[0].device, dtype=torch.float64)
    size = RECIPE["batch"]
    batches = (RECIPE["samples"] + size - 1) // size
    for step, batch in enumerate(zip(*(x.split(size) for x in samples), strict=True), 1):
        b, h, logits, grid, mana, card, cell, reward = batch
        heads.zero_grad(set_to_none=True)
        scores, gate, _, z = net(b, mana, h, logits)
        with torch.no_grad():
            old_gate = frozen(b, mana, h, logits)[1]
        locations = grid + net.spatial(card) + net.place(torch.cat((z, net.card(card)), 1))
        weight = (reward * RECIPE["outcome_scale"]).exp()
        weight = weight / weight.mean()
        loss = torch.stack(((weight * F.cross_entropy(scores, card, reduction="none")).mean(),
                            (weight * F.cross_entropy(locations, cell, reduction="none")).mean(),
                            F.mse_loss(gate, old_gate)))
        (loss[0] + loss[1] + RECIPE["gate_anchor"] * loss[2]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        for group in groups:
            group["lr"] = group["peak"] * quality.lr_factor(step, batches)
        optimizer.step()
        total += loss.detach() * len(b)
    heads.zero_grad(set_to_none=True)
    a, b, c = (total / RECIPE["samples"]).tolist()
    report = dict(recipe=RECIPE, reflected=flipped, steps=batches, card_nll=a, cell_nll=b, gate_mse=c)
    if not 0 < flipped < RECIPE["samples"] or not all(isfinite(x) and x > 0 for x in (a, b, c)):
        raise ValueError("局势训练统计异常")
    print("原生局势后训练完成", report, flush=True)
    return report


def verify(report):
    if (report["recipe"] != RECIPE or not 0 < report["reflected"] < RECIPE["samples"]
            or report["steps"] != (RECIPE["samples"] + RECIPE["batch"] - 1) // RECIPE["batch"]
            or not all(isfinite(report[k]) and report[k] > 0 for k in ("card_nll", "cell_nll", "gate_mse"))):
        raise ValueError("原生局势训练配方或监督统计不符")
