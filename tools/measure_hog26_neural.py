"""从冻结同卡组评估的原生决策记录复测记牌、预判及端上推理。"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from native_runner.training.replay252k import export, ladder, neural, reinforcement, train, volume
from tools.hog26_scout_metrics import evaluate_scout, labels


def check_history(history, info):
    """用两侧实际动作重建出牌先后和可见性，不能提前读到本拍或之后的事件。"""
    plays = info[info[:, 7] > 0]
    for lane, tokens in enumerate(history):
        rows = info[info[:, 0] == lane]
        actions = plays[plays[:, 0] // 2 == lane // 2]
        events = actions[np.lexsort((actions[:, 0], actions[:, 9]))]
        own = events[:, 0] == lane
        ticks = events[:, 9] + 1
        expected = np.column_stack((events[:, 7], 1 + own, (events[:, 8]+1) * own, ticks // 20))
        if (tokens[0].any() or not np.array_equal(tokens[1:len(expected)+1, :4], expected)
                or not np.array_equal(rows[:, 1], np.searchsorted(ticks, rows[:, 9], side="right"))):
            raise ValueError("历史前缀与公开出牌、执行时点或落点遮蔽不符")


@torch.inference_mode()
def measure(run, evaluation, *, apk=None):
    from fl_royale.on_device.python.replay_policy import Hog26Policy

    audit = json.loads((evaluation / "audit.json").read_text())
    report = json.loads((evaluation / "result.json").read_text())
    target = volume.evaluation_target(report)
    if (audit["matchup"] != ladder.evaluation_recipe(target, mirror=True) or audit["matches"] != target
            or report["players"]["hog"]["sha256"] != train.digest(run / "best.pt")
            or audit["opponent_sha256"] != report["players"]["general"]["sha256"] or audit["rejected"]):
        raise ValueError("缺少同权重的完整镜像评估")
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if audit["opponent_sha256"] != state["general_sha256"]:
        raise ValueError("评估对手与冻结训练对手不符")
    buffer = io.BytesIO()
    model = export.write_mobile_weights(state, buffer, tactics=True).cuda().eval()
    buffer.seek(0)
    with np.load(buffer) as weights:
        weights_dict = dict(weights)
        mobile = Hog26Policy(weights_dict)
    if apk:
        installed = Hog26Policy.load(apk)
        if installed.cards != mobile.cards or installed.w.keys() != mobile.w.keys():
            raise ValueError("安装包的词表或网络结构不同")
        for name in mobile.w:
            np.testing.assert_array_equal(installed.w[name], mobile.w[name])
        mobile = installed
    heads = reinforcement.restore(state).cuda().eval()
    games = list(volume.read(evaluation, report["journal"], "duel-1.jsonl.gz"))
    blocks = []
    errors = []
    probabilities = []
    changed = np.zeros(3, dtype=int)

    def dist(logits):
        scale = np.exp(logits.astype(np.float64) - logits.max())
        return scale / scale.sum()

    def distributions(values, n):
        return (dist(np.array([0., values[0]])), dist(values[1:1+n]), dist(values[1+n:]))
    offset = 0
    for file, digest in sorted(audit["observations"].items()):
        path = evaluation / "observations" / file
        if train.digest(path) != digest or file != f"{offset:03}.npz":
            raise ValueError("验收采集编号或摘要不符")
        with np.load(path) as pack:
            history, info = pack["hist"], pack["info"]
        check_history(history, info)
        lanes = info[:, 0]
        played = info[:, 7] > 0
        times = [np.sort(info[played & (lanes//2 == i), 9]) + 1 for i in range(len(history)//2)]
        block = games[offset:offset + len(history)//2]
        if not np.array_equal(np.bincount(lanes[played]), np.array([g["plays"] for g in block]).ravel()):
            raise ValueError("标签出牌数与原生记录不符")
        offset += len(block)
        keep = np.isin(lanes, [2*i + g["hog_owner"] for i, g in enumerate(block)])
        targets = labels(info)[keep]
        rows = info[keep]
        tokens = torch.as_tensor(history, device="cuda").long()
        h = model.encode(tokens)
        ids = torch.as_tensor(rows[:, :2], device="cuda").long()
        hidden = h[ids[:, 0], ids[:, 1]]
        board = torch.as_tensor(rows[:, 9:], device="cuda")
        if heads.tactics.events is not None:
            events = neural.public_events(tokens, ids[:, 0], ids[:, 1])
            board = torch.cat((board, events.int()), 1)
        mana = torch.as_tensor(rows[:, 2:3], device="cuda") / 100000.
        blocks.append((hidden, board, mana, torch.as_tensor(targets, device="cuda")))
        plays = np.flatnonzero(rows[:, 7])
        sample = plays[np.linspace(0, len(plays)-1, min(64, len(plays)), dtype=int)]
        idx = torch.as_tensor(sample, device="cuda")
        card = torch.as_tensor(rows[sample, 7], device="cuda").long()
        valid = torch.ones((len(idx), 576), device="cuda", dtype=torch.bool)
        # 从每个采样点的真实历史复算轮转、上次落点与动作分数。
        from native_runner.training.replay252k.model import rotation_history
        side = torch.full_like(tokens[:, :, 0], 2)
        ages, cells, _ = rotation_history(tokens, side, with_cells=model.placement is not None)
        current = tuple(ids[idx].T)
        age = ages[current]
        previous = None if cells is None else cells[current]
        u = hidden[idx] + model.s.weight[2]
        base = model.card_scores(u, age)
        if model.confidence is not None:
            base[:, 2:] += model.confidence(u)[:, 2:].clamp(-.5, .25)
        logits = torch.full_like(base, -torch.inf)
        logits.scatter_(1, torch.as_tensor(rows[sample, 3:7], device="cuda").long(), 0.)
        logits[:, 0] = -torch.inf
        logits += base
        scores, gate, _, z = heads.tactics(board[idx], mana[idx], hidden[idx], logits)
        gate += heads.gate(torch.cat((hidden[idx], mana[idx]), 1)).squeeze(1)
        grid = heads.tactics.grid(z, u, previous, card, valid, dict(model.named_parameters()))
        cpu = torch.cat((gate[:, None], scores, grid), 1).cpu().numpy()
        last = None
        for j, k in enumerate(sample):
            lane, pos = rows[k, :2]
            if lane != last:
                mobile = Hog26Policy.load(apk) if apk else Hog26Policy(weights_dict)
                last = lane
            for event in history[lane, mobile.count:pos+1]:
                # 公开事件的精确执行拍来自轮转记录，不能用取整后的整秒反推。
                when = times[lane//2][mobile.count-1]
                mobile.append(*map(int, event[:3]), int(when))
            np.testing.assert_array_equal(mobile.age[2], age[j].cpu().numpy())
            if previous is not None:
                np.testing.assert_array_equal(mobile.last_cell[2], previous[j].cpu().numpy())
            if heads.tactics.events is not None:
                np.testing.assert_array_equal(mobile.public_events, events[k].view(2, 8).T.cpu().numpy())
            available = [int(c) for c in rows[k, 3:7] if c]
            g, acts, ctx = mobile.scores(rows[k, 9:], rows[k, 2], available)
            values = np.r_[g, acts, mobile.grid(ctx, rows[k, 7]).ravel()]
            actual = np.r_[cpu[j, 0], cpu[j, np.array(available)+1], cpu[j, 125:]]
            np.testing.assert_allclose(values, actual, atol=1.e-4, rtol=1.e-5)
            errors.append(abs(values - actual).max())
            for index, (a, b) in enumerate(zip(distributions(values, len(available)),
                                                distributions(actual, len(available)), strict=True)):
                np.testing.assert_allclose(a, b, atol=1.e-4, rtol=0.)
                changed[index] += int(a.argmax() != b.argmax())
                probabilities.append(abs(a - b).max())
    if offset != target:
        raise ValueError("验收记录不全")
    merged = tuple(torch.cat(parts) for parts in zip(*blocks, strict=True))
    return dict(games=offset, samples=len(merged[0]), mobile_rows=len(errors), max_error=float(max(errors)),
                max_probability_error=float(max(probabilities)), argmax_changes=changed.tolist(),
                apk_sha256=train.digest(apk) if apk else None, scout=evaluate_scout(heads.tactics, merged))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--apk", type=Path)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2))
