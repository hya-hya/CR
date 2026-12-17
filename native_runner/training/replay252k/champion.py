"""终极冠军胜局的因果动作监督。只用公开事件，未知手牌、塔血、实体、圣水不填入回放。"""
import json

import numpy as np
import torch
from torch.nn import functional as F

RECIPE = dict(version=1, source="IL_Replay_1115/Ultimate Champion",
              sha256="f377062665052a2199a3b92331af2e431ceecc2b937d471f301dd25c00ea5b24",
              games=2004, plays=112635, test=232, batch=16, lr=4e-6, pace_lr=.002, window=5)


def load(path, cards, *, test):
    from .train import digest, pack

    if digest(path) != RECIPE["sha256"]:
        raise ValueError("终极冠军回放摘要不符")
    with np.load(path) as a:
        mask = a["test"] == test
        if a["cards"].tolist() != cards or mask.sum() != RECIPE["test" if test else "games"]:
            raise ValueError("终极冠军分区或词表不符")
        events = a["z"][np.repeat(mask, a["n"])]
        return pack(events, a["n"][mask], True, "cuda"), a["tags"][mask]


def windows(table):
    """每五拍预测下一窗是否有己方出牌。只看到窗口起点，末尾未满窗不标负例。"""
    step = RECIPE["window"]
    ticks = table[:, :, 6].long()
    end = ticks.amax(1, keepdim=True)
    starts = torch.arange(130, 6000, step, device=table.device)
    lane, col = torch.where(starts + step <= end)
    now = starts[col]
    past = torch.searchsorted(ticks.cummax(1).values, starts.expand(len(table), -1).contiguous(),
                              right=True)
    pos = past[lane, col] - 1
    own = ((table[:, :, 1] == 2) & (table[:, :, 0] >= 2)).long().cumsum(1)
    last = torch.searchsorted(ticks.cummax(1).values, (starts+step).expand(len(table), -1).contiguous(),
                              right=True)[lane, col] - 1
    return lane, pos, now, now - ticks[lane, pos], (own[lane, last] > own[lane, pos]).float()


def objective(model, head, table, history):
    # 最后一项是填充。选牌与落点只取上一事件的隐层，绝不把标签本身喂给编码器。
    h = model.encode(history)
    target = table[:, 1:, :3].long()
    own = target[:, :, 1] == 2
    card = target[:, :, 0]
    (_, scores, _, grid), _, _ = model.predict_encoded(h, history, target[:, :, 1], card)
    lane, pos, now, elapsed, label = windows(table)
    pace = head.timing(h[lane, pos].detach(), now, elapsed)
    return (F.cross_entropy(scores[own], card[own]), F.cross_entropy(grid[own], target[:, :, 2][own]-1),
            F.binary_cross_entropy_with_logits(pace, label), own.sum(), len(label), label.sum())


def fit(path, cards, model, heads, out, seed):
    from .train import inputs, mask_own_cells

    table, tags = load(path, cards, test=False)
    rng = torch.Generator(device=table.device).manual_seed(seed + 2**38)
    opt = torch.optim.AdamW([dict(params=model.parameters(), lr=RECIPE["lr"]),
                             dict(params=heads.tactics.pace.parameters(), lr=RECIPE["pace_lr"])])
    sums = torch.zeros(6, device=table.device, dtype=torch.float64)
    for ids in torch.randperm(len(table), device=table.device, generator=rng).split(RECIPE["batch"]):
        batch = table[ids]
        history = inputs(batch, True)
        rates = torch.rand((len(ids), 1), device=table.device, generator=rng)
        history = mask_own_cells(history, rates, rng)
        card, grid, pace, plays, count, hits = objective(model, heads.tactics, batch, history)
        opt.zero_grad(set_to_none=True)
        (card + grid + pace).backward()
        for group in opt.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
        opt.step()
        sums += torch.stack((card*plays, grid*plays, pace*count, plays, hits, hits.new_tensor(count))).detach()
    a, b, c, plays, hits, count = sums.tolist()
    if plays != RECIPE["plays"] or not 0 < hits < count:
        raise ValueError("终极冠军监督覆盖不全")
    report = dict(recipe=RECIPE, plays=int(plays), windows=int(count), active=int(hits),
                  card_nll=a/plays, cell_nll=b/plays, timing_bce=c/count)
    np.savetxt(out / "champion_train.txt", tags, fmt="%s")
    (out / "champion.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print("终极冠军专精完成", report, flush=True)


def evidence(directory):
    from .train import digest

    tags = (directory / "champion_train.txt").read_text().splitlines()
    report = json.loads((directory / "champion.json").read_text())
    if (len(tags) != len(set(tags)) or len(tags) != RECIPE["games"] or report["recipe"] != RECIPE
            or report["plays"] != RECIPE["plays"] or not 0 < report["active"] < report["windows"]
            or not all(0 < report[k] < float("inf") for k in ("card_nll", "cell_nll", "timing_bce"))):
        raise ValueError("终极冠军训练记录不全")
    return dict(report=report, tags_sha256=digest(directory / "champion_train.txt"))


WINS = dict(sha256="2e11ab938167c779c60ee0f90c0a9cb60734674d00087019637dc93c4db99928",
            games=439, plays=16640, windows=321711, lr=.003, batch=512, anchor=.2)


def fit_wins(path, parent, state, model, heads, seed):
    """只用父模型交叉训练胜局教局势分支。用已学天梯分布约束偏移，推理不读取教师。"""
    from . import neural, train
    from .model import rotation_history

    if train.digest(path) != WINS["sha256"]:
        raise ValueError("原生训练胜局摘要不符")
    with np.load(path) as a:
        if (a["parent"].item() != parent or a["journal"].item() != state["metrics"]["duels"]["journal"]["sha256"]
                or len(a["n"]) != WINS["games"] or len(a["info"]) != WINS["windows"]):
            raise ValueError("胜局必须来自直接父模型交叉训练")
        x = torch.as_tensor(a["info"], device="cuda").long()
        history = train.inputs(train.pack(a["z"], a["n"], True, "cuda"), True)
    head = heads.tactics
    with torch.no_grad():
        lane, pos = x[:, 0], x[:, 1]
        board = torch.cat((x[:, 9:], neural.public_events(history, lane, pos)), 1)
        water = x[:, 2:3] / 100000.
        h = model.encode(history)[lane, pos]
        age, cells, _ = rotation_history(history, torch.full_like(history[:, :, 0], 2),
                                          with_cells=model.placement is not None)
        u = h + model.s.weight[2]
        logit = model.card_scores(u, age[lane, pos])
        if model.confidence is not None:
            logit += model.confidence(u).clamp(-.5, .25)
        blocked = torch.ones_like(logit, dtype=torch.bool)
        blocked.scatter_(1, x[:, 3:7], False)
        blocked[:, 0] = True
        logit.masked_fill_(blocked, -torch.inf)
        action = x[:, 7]
        played = torch.where(action > 0)[0]
        if len(played) != WINS["plays"] or blocked[played, action[played]].any():
            raise ValueError("训练胜局的落牌数量或手牌不符")
        previous = None if cells is None else cells[lane[played], pos[played]]
        valid = torch.ones((len(played), 576), device=x.device, dtype=torch.bool)
        loc = train.training_core.ops().placement(u[played], previous, action[played], valid,
                                                  dict(model.named_parameters()))
        pace = torch.cat([head.timing(part, b[:, 0], b[:, 1]) for part, b in
                          zip(h.split(8192), board.split(8192), strict=True)])
        grid_id = (action > 0).long().cumsum(0)-1
    # 监督目标由实际执行标签与天梯网络的软标签共同构成。没有固定手牌、费用、格子或连招。
    params = [p for layer in (head.hand, head.belief, head.encode, head.towers, head.board_norm,
                              head.action, head.card, head.place, head.spatial, heads.gate)
              for p in layer.parameters()]
    opt = torch.optim.AdamW(params, lr=WINS["lr"])
    rng = torch.Generator(device=x.device).manual_seed(seed+2**39)

    def distill(scores, source, target):
        soft = source.softmax(1)
        hard = F.one_hot(target, source.size(1)).float()
        return F.cross_entropy(scores.masked_fill(source.isneginf(), -1e8), torch.lerp(hard, soft, WINS["anchor"]))

    for ids in torch.randperm(len(x), device=x.device, generator=rng).split(WINS["batch"]):
        active = action[ids] > 0
        j = ids[active]
        gate, timing = heads.gate(torch.cat((h[ids], water[ids]), 1)).flatten(), pace[ids]
        scores, play_logit, _, z = head(board[ids], water[ids], h[ids], logit[ids])
        target = torch.lerp(active.float(), timing.sigmoid(), WINS["anchor"])
        loss = F.binary_cross_entropy_with_logits(gate + play_logit, target)
        if len(j):
            base = loc[grid_id[j]]
            grid = base + head.spatial(action[j]) + head.place(torch.cat((z[active], head.card(action[j])), 1))
            loss = loss + distill(scores[active], logit[j], action[j]) + distill(grid, base, x[j, 8])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
    print("父模型训练胜局与天梯网络联合监督完成", WINS, flush=True)
