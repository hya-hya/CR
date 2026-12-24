"""复测终极冠军留出胜局上的历史分支，以及原生对局中同一可出牌集合下的最高分选择。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from native_runner.training.replay252k import champion, neural, reinforcement, train, volume
from native_runner.training.replay252k.model import rotation_history


@torch.no_grad()
def holdout(model, head, table):
    # 回放没有连续局势。这里只评价历史网络，不能当作整套策略的原生动作命中率。
    result = torch.zeros(9, device=table.device, dtype=torch.float64)
    for batch in table.split(32):
        history = train.inputs(batch, True)
        target = batch[:, 1:, :3].long()
        own = target[:, :, 1] == 2
        (_, score, _, grid), _ = model.predict(history, target[:, :, 1], target[:, :, 0])
        card_hit = score.argmax(-1) == target[:, :, 0]
        cell_hit = grid.argmax(-1) == target[:, :, 2]-1
        a, b, c, plays, windows, _ = champion.objective(model, head, batch, history)
        result += torch.stack((plays, a*plays, b*plays, c*windows, plays.new_tensor(windows),
                               (own & card_hit).sum(), (own & cell_hit).sum(),
                               (own & cell_hit & card_hit).sum(), own.sum()))
    n, a, b, c, windows, card, grid, joint, check = result.tolist()
    if n != check or len(table) != champion.RECIPE["test"]:
        raise ValueError("留出集样本数不符")
    return dict(games=len(table), plays=int(n), card_nll=a/n, cell_nll=b/n, timing_bce=c/windows,
                card=card/n, cell_given_card=grid/n, joint=joint/n)


@torch.no_grad()
def choices(model, heads, evaluation, digest):
    audit = json.loads((evaluation/"audit.json").read_text())
    report = json.loads((evaluation/"result.json").read_text())
    target = volume.evaluation_target(report)
    if (report["players"]["hog"]["sha256"] != digest or audit["matches"] != target
            or report["frozen"] != audit["frozen"] or audit["rejected"]):
        raise ValueError("验收权重或对局不符")
    games = list(volume.read(evaluation, report["journal"], "duel-1.jsonl.gz"))
    cursor = 0
    counts = defaultdict(Counter)
    for name, sha in sorted(audit["observations"].items()):
        path = evaluation/"observations"/name
        if train.digest(path) != sha or name != f"{cursor:03}.npz":
            raise ValueError("对局输入摘要不符")
        with np.load(path) as a:
            history, info = a["hist"], a["info"]
        block = games[cursor:cursor+len(history)//2]
        cursor += len(block)
        own = np.isin(info[:, 0], [2*i+g["hog_owner"] for i, g in enumerate(block)])
        # 仅取确有多种合法选择的出牌点，读取采样之前的网络最大分，排除随机抽样的影响。
        rows = info[own & (info[:, 7] > 0) & ((info[:, 3:7] > 0).sum(1) >= 2)]
        tokens = torch.tensor(history, device="cuda").long()
        x = torch.tensor(rows, device="cuda").long()
        lane, pos = x[:, 0], x[:, 1]
        h = model.encode(tokens)[lane, pos]
        ages, _, _ = rotation_history(tokens, torch.full_like(tokens[:, :, 0], 2))
        u = h + model.s.weight[2]
        logits = model.card_scores(u, ages[lane, pos])
        if model.confidence is not None:
            logits += model.confidence(u).clamp(-.5, .25)
        blocked = torch.ones_like(logits, dtype=torch.bool)
        blocked.scatter_(1, x[:, 3:7], False)
        blocked[:, 0] = True
        board = torch.cat((x[:, 9:], neural.public_events(tokens, lane, pos)), 1)
        scores = heads.tactics(board, x[:, 2:3]/100000., h, logits.masked_fill(blocked, -torch.inf))[0]
        for row, best in zip(rows, scores.argmax(1).tolist(), strict=True):
            counts[tuple(sorted(row[3:7]))][best] += 1
    if cursor != target:
        raise ValueError("验收对局缺失")
    total = sum(sum(v.values()) for v in counts.values())
    return dict(plays=total, sets=len(counts), varied_sets=sum(len(v)>1 for v in counts.values()),
                outside_modal_choice=1-sum(max(v.values()) for v in counts.values())/total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "evaluation"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train.verify_selection(args.run)
    with np.load(args.cache) as data:
        cards = data["cards"].tolist()
    state, sha = train.load_checkpoint(args.run, cards)
    policy = train.Policy.from_weights(state["weights"]).cuda().eval()
    heads = reinforcement.restore(state).cuda().eval()
    result = dict(sha256=sha, choices=choices(policy, heads, args.evaluation, sha))
    if heads.tactics.pace is not None:
        table, tags = champion.load(args.cache, cards, test=True)
        if set(tags) & set((args.run/"champion_train.txt").read_text().splitlines()):
            raise ValueError("专精训练与留出集重叠")
        result["history"] = holdout(policy, heads.tactics, table)
    print(json.dumps(result, indent=2, allow_nan=False))
