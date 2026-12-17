"""从本仓原生对局训练端上局势网络。预训练文件不能作为完成整轮或达标的证据。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from native_runner.training.replay252k import hog26, neural, train, volume


def labels(info):
    """只把对手实际执行的普通牌用作标签，未观察完整时距的末段按删失处理。"""
    result = np.full((len(info), 7), -1, np.int64)
    edges = np.searchsorted(info[:, 0], np.arange(info[-1, 0] + 2))
    for lane in range(len(edges) - 1):
        section = slice(edges[lane], edges[lane + 1])
        now = info[section, 9]
        other = lane ^ 1
        events = info[edges[other]:edges[other + 1]]
        plays = events[events[:, 7] > 0]
        if not len(plays) or not len(now):
            raise ValueError("原生对局缺少双侧实际出牌")
        ticks = plays[:, 9] + 1
        count = np.searchsorted(ticks, now, side="right")
        prev = count[:, None] - np.arange(1, 5)
        result[section, :4] = np.where(prev >= 0, plays[prev.clip(0), 7], -1)
        for k, horizon in enumerate((20, 60, 120), 4):
            nxt = count.clip(max=len(plays) - 1)
            last = np.maximum(now[-1], events[-1, 9])
            result[section, k] = np.where((count < len(plays)) & (ticks[nxt] <= now + horizon),
                                          plays[nxt, 7], np.where(now + horizon <= last, 0, -1))
    return result


@torch.no_grad()
def features(model, files, *, sequence=False):
    blocks = []
    for path in files:
        with np.load(path) as pack:
            history, info = pack["hist"], pack["info"]
        target = labels(info)
        tokens = torch.as_tensor(history, device="cuda").long()
        h = model.encode(tokens)
        ids = torch.as_tensor(info[:, :2], device="cuda").long()
        hidden = h[ids[:, 0], ids[:, 1]]
        board = torch.as_tensor(info[:, 9:], device="cuda")
        if sequence:
            board = torch.cat((board, neural.public_events(tokens, ids[:, 0], ids[:, 1]).int()), 1)
        blocks.append((hidden, board,
                       torch.as_tensor(info[:, 2:3], device="cuda") / 100000.,
                       torch.as_tensor(target, device="cuda")))
    return tuple(torch.cat(parts) for parts in zip(*blocks, strict=True))


def train_scout(head, tensors, steps=1200):
    hidden, board, mana, targets = tensors
    params = [*head.scout.parameters(), *head.predict.parameters()]
    if head.events is not None:
        params.extend(head.events.parameters())
    opt = torch.optim.AdamW(params, lr=.003)
    for step in range(steps):
        ids = torch.randint(len(hidden), (2048,), device="cuda")
        _, pred = head.context(board[ids], mana[ids], hidden[ids])
        loss = F.cross_entropy(pred.flatten(0, 1), targets[ids].flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("对手记忆和预判损失异常")
    return len(hidden)


@torch.no_grad()
def evaluate_scout(head, tensors):
    hidden, board, mana, targets = tensors
    pred = torch.cat([head.context(b, e, h)[1].argmax(-1) for h,b,e in
                      zip(hidden.split(4096), board.split(4096), mana.split(4096), strict=True)])
    valid = targets >= 0
    match = pred == targets
    def ratio(mask):
        return dict(samples=int(mask.sum()), correct=int((mask & match).sum()))
    result = {}
    for name, j in zip(("recent1", "recent2", "recent3", "recent4", "1s", "3s", "6s"), range(7), strict=True):
        mask = torch.zeros_like(valid)
        mask[:, j] = valid[:, j]
        result[name] = ratio(mask)
        if j >= 4:
            result[name]["actual_play"] = ratio(mask & (targets >= 2))
    return result


def scout(parent, clean, directory, out):
    torch.manual_seed(171217)
    with np.load("artifacts/replay252k/data.npz") as a:
        cards = a["cards"].tolist()
    state, sha = train.load_checkpoint(parent, cards)
    before, original = train.load_checkpoint(clean, cards)
    if sha != neural.BASELINE or original != neural.CLEAN:
        raise ValueError("速猪训练基准不符")
    model = train.Policy.from_weights(state["weights"]).cuda().eval().requires_grad_(False)
    from native_runner.training.replay252k import reinforcement as rl
    heads = rl.restore(state).cuda()
    neural.reset(model, heads, state, before)
    files = sorted(directory.glob("*.npz"))
    report = json.loads((directory / "result.json").read_text())
    games = list(volume.read(directory, report["journal"], "duel-1.jsonl.gz"))
    if len(games) != 500 or report["teacher"]["sha256"] != sha or len(files) != 16:
        raise ValueError("旧模型训练样本不完整")
    data = features(model, files[:-2])
    count = train_scout(heads.tactics, data)
    metrics = evaluate_scout(heads.tactics, features(model, files[-2:]))
    print(json.dumps(metrics, ensure_ascii=False))
    with out.open("xb") as f:
        torch.save(dict(parent=sha, clean=original, cards=cards, recipe=neural.RECIPE,
                        examples=count, metrics=metrics, sources={p.name:train.digest(p) for p in files},
                        tactics=heads.tactics.state_dict(), gate=heads.gate.state_dict()), f)


def transfer(scout_path, search, out):
    """以固定赛程中每组实测胜局数选取进化学习得到的分类参数，再由 PPO 联合优化。"""
    state = torch.load(scout_path, map_location="cpu", weights_only=True)
    path = search / "pop0.npz"
    with np.load(path) as a:
        t, cells, prior, outcomes = (a[k] for k in ("theta", "cells", "prior", "rewards"))
    report = json.loads((search / "journal0.json").read_text())
    games = list(volume.read(search, report, "duel-1.jsonl.gz"))
    if len(games) != 500 or not np.array_equal(outcomes, [g["result"][g["hog_owner"]] for g in games]):
        raise ValueError("探索模型与原生收益不一致")
    params, ids, counts = np.unique(np.column_stack((t,cells)), axis=0, return_inverse=True, return_counts=True)
    wins = np.bincount(ids.ravel(), weights=(outcomes.reshape(-1, 2) == 1).sum(1))
    if not np.all(counts == counts[0]) or min(counts) < 5:
        raise ValueError("候选策略没有相同数量的换边对")
    best = np.argmax(wins)
    row = params[best]
    keys = [state["cards"].index(k) + 1 for k in hog26.DECK]
    state["gate"]["weight"][0, -1] = float(row[0])
    state["gate"]["bias"][0] = float(row[1])
    state["tactics"]["action.bias"][np.array(keys) + 2] = torch.tensor(row[2:10], dtype=torch.float32)
    logits = np.log(prior + 1e-6)
    logits[np.arange(len(keys)), row[10:].astype(int)] = 10.
    state["tactics"]["spatial.weight"][keys] = torch.tensor(logits, dtype=torch.float32)
    state["search"] = dict(sha256=train.digest(path), journal=report, wins=int(wins[best]),
                           games=int(2*counts[best]), candidates=len(params))
    print(state["search"])
    with out.open("xb") as f:
        torch.save(state, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, args in (("scout", ["parent", "clean", "directory", "out"]),
                       ("transfer", ["scout_path", "search", "out"])):
        cmd = sub.add_parser(name)
        for arg in args:
            cmd.add_argument(arg, type=Path)
    options = vars(parser.parse_args())
    (scout if options.pop("action") == "scout" else transfer)(**options)
