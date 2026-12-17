"""只在训练时用原生扣血样本做法术终结的反事实监督。评估和部署不读取伤害表。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from native_runner.training.replay252k import train, neural
from tools.train_hog26_neural import features, train_scout


def effects(rows, card):
    """两秒观测窗内的单次塔伤众数，与造成该伤害时最常见的相对落点。"""
    observed = []
    for i in np.flatnonzero(rows[:, 7] == card):
        window = rows[i:i + 10]
        window = window[(window[:, 0] == rows[i, 0]) & (window[:, 9] <= rows[i, 9] + 40)]
        damage = -np.diff(window[:, 19:21], axis=0)
        for step, side in zip(*np.nonzero(damage > 0), strict=True):
            spot = int(rows[i, 8])
            if side:
                spot += 17 - 2 * (spot % 18)
            observed.append((int(damage[step, side]), spot))
    freq = Counter(d for d, _ in observed)
    amount, support = freq.most_common(1)[0]
    if support < 8 or len(freq) > 1 and support <= 2 * freq.most_common(2)[1][1]:
        raise ValueError("塔伤样本不足或没有稳定众数")
    spot = Counter(s for d, s in observed if d == amount).most_common(1)[0][0]
    return dict(amount=amount, support=support, spots=[spot, spot + 17 - 2 * (spot % 18)])


def finish(state, head, tensors, rows, steps=2500):
    spell = state["cards"].index("fireball") + 1
    evidence = effects(rows, spell)
    hidden, board, mana, _ = tensors
    assert len(rows) == len(hidden)
    slots = torch.as_tensor(rows[:, 3:7], device="cuda").long()
    sides = board[:, 10:12]
    positive = ((sides > 0) & (sides <= evidence["amount"])) & (slots == spell).any(1, keepdim=True)
    ids, side = torch.where(positive)
    inactive = torch.where(~positive.any(1))[0]
    spots = torch.tensor(evidence["spots"], device="cuda")[side]
    gate = state["gate"]
    base = gate["weight"][0, -1].item()
    bias = gate["bias"].item()
    head.towers = neural.Towers().cuda()
    params = [*head.towers.parameters(), head.action.weight, *head.place.parameters()]
    opt = torch.optim.AdamW(params, lr=.003)
    print("训练标签", evidence, "阳性窗口", len(ids), flush=True)
    for step in range(steps):
        choice = torch.randint(len(ids), (256,), device="cuda")
        sample = torch.cat((ids[choice], inactive[torch.randint(len(inactive), (768,), device="cuda")]))
        with torch.no_grad():
            z, _ = head.context(board[sample], mana[sample], hidden[sample])
            mask = torch.zeros(len(z), 124, dtype=torch.bool, device="cuda")
            mask.scatter_(1, slots[sample], True)
            mask[:, 0] = False
        z = z + head.towers(board[sample], mask)
        pred = head.action(z)
        g = pred[:, 0] + base * mana[sample, 0] + bias
        scores = pred[:256, 2:].masked_fill(~mask[:256], -torch.inf)
        casts = torch.full_like(choice, spell)
        grid = head.grid(z[:256], None, None, casts, torch.ones((len(casts), 576), device="cuda", dtype=torch.bool), None)
        action = F.softplus(-g[:256]).mean() + F.cross_entropy(scores, casts) + F.cross_entropy(grid, spots[choice])
        # 对其余真实局面，蒸馏已选策略的选牌、等待和落点分布，防止遗忘。
        cards = slots[sample[256:], torch.randint(4, (768,), device="cuda")]
        delta = head.place(torch.cat((z[256:], head.card(cards).detach()), 1))
        preserve = (pred[256:] - head.action.bias).square().sum(1).mean() + delta.square().sum(1).mean()
        loss = action + .3 * preserve
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.)
        opt.step()
        if step % 500 == 0 or step + 1 == steps:
            print(step, float(action.detach()), float(preserve.detach()), flush=True)
    if not torch.isfinite(loss):
        raise ValueError("终局网络损失异常")
    return dict(effect=evidence, windows=len(ids), steps=steps)


def fit(directory, warm, out, sequence=False):
    torch.manual_seed(20261217)
    state = torch.load(warm, map_location="cpu", weights_only=True)
    parent = directory.parent / "ladder/round-2"
    checkpoint, sha = train.load_checkpoint(parent, state["cards"])
    if sha != neural.BASELINE or state["parent"] != sha:
        raise ValueError("旧速猪权重不一致")
    model = train.Policy.from_weights(checkpoint["weights"]).cuda().eval().requires_grad_(False)
    head = neural.NeuralTactics(sequence=sequence).cuda()
    if sequence:
        weights = head.state_dict()
        weights.update({k:v for k,v in state["tactics"].items() if not k.startswith(("scout.", "predict."))})
        head.load_state_dict(weights)
        state["sequence"] = True
    else:
        head.load_state_dict(state["tactics"])
    files = [path for folder in ("teacher", "explore", "refine")
             for path in sorted((directory / folder).glob("[0-9]*.npz"))[:-2]]
    tensors = features(model, files, sequence=sequence)
    rows = np.concatenate([np.load(path)["info"] for path in files])
    print("原生输入", len(rows), flush=True)
    state["examples"] = train_scout(head, tensors, steps=6000 if sequence else 2500)
    state["finish"] = finish(state, head, tensors, rows)
    state["sources"] = {str(p.relative_to(directory)): train.digest(p) for p in files}
    state["tactics"] = head.cpu().state_dict()
    state.pop("metrics")
    with out.open("xb") as f:
        torch.save(state, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "warm", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sequence", action="store_true", help="使用对手公开出牌和时间训练独立记牌网络")
    fit(**vars(parser.parse_args()))
