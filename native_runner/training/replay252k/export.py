"""将已评估的最优模型导出至本次训练目录，校验移动端逐事件计算。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fl_royale.on_device.python.replay_policy import ReplayPolicy
from native_runner.royaleapi_replay import resolve_native_card

from .model import Policy
from .train import DATA_SHA, MOBILE_SCENARIOS, digest, inputs, load_checkpoint, mask_own_cells, pack


def write_mobile_weights(state, file, *, tactics=False):
    """训练复核和构建共用同一份词表、结构检查和权重序列化。"""
    if tactics != ("hog26_tactics" in state):
        raise ValueError("端上策略与局势头不匹配，不能丢弃局势头导出")
    extra = {}
    if tactics:
        from .neural import RECIPE
        from .reinforcement import restore

        if (state["hog26_tactics"].get("recipe") != RECIPE
                or any(k in state for k in ("hog26_prior", "hog26_prior_applied"))):
            raise ValueError("端上速猪只允许纯神经权重，不能导出旧人工校准策略")

        heads = restore(state)
        if not hasattr(heads, "tactics"):
            raise ValueError("缺少速猪局势权重")
        extra = {k: v.numpy() for k, v in heads.state_dict().items()}
    if state["data_sha256"] != DATA_SHA or state["cards"][0] != "<技能>":
        raise ValueError("模型数据来源或技能标记不一致")
    model = Policy.from_weights(state["weights"]).eval()
    ids = [resolve_native_card(key).card_id for key in state["cards"][1:]]
    if len(ids) != 122 or len(set(ids)) != 122 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("卡牌映射或模型参数异常")
    np.savez(file, ids=ids, **extra, **{k: v.numpy() for k, v in model.state_dict().items()})
    return model


@torch.inference_mode()
def export(run, data):
    if digest(data) != DATA_SHA:
        raise ValueError("训练缓存发生变化")
    with np.load(data) as cache:
        state, _ = load_checkpoint(run, cache["cards"].tolist())
        lengths = cache["n"]
        i = int(lengths.argmax())
        start = lengths[:i].sum()
        z = cache["z"][start : start + lengths[i]]
    with TemporaryDirectory(dir=run) as tmp:
        file = Path(tmp) / "replay.npz"
        model = write_mobile_weights(state, file)
        for mobile, missing in [(False, 0), *((True, rate) for rate in MOBILE_SCENARIOS.values())]:
            with np.load(file) as archive:
                policy = ReplayPolicy(archive)
            table = pack(z, np.array([len(z)]), mobile, "cpu")
            x = inputs(table, mobile)
            if missing:
                x = mask_own_cells(x, missing, torch.Generator().manual_seed(20261216))
            side = torch.full_like(x[..., 0], 2)
            cards = table[:, 1:, 0]
            (_, logits, _, grid), _ = model.predict(x, side, cards)
            for j, (card, owner, cell, tick) in enumerate(z[z[:, 0] != 1] if mobile else z):
                score = policy.card_scores(2)
                loc = policy.placement_scores(2, card)
                np.testing.assert_allclose(score, logits[0, j].numpy(), atol=1e-4, rtol=1e-5)
                np.testing.assert_allclose(loc, grid[0, j].numpy(), atol=1e-4, rtol=1e-5)
                policy.append(card, owner, int(x[0, j + 1, 2]), tick)
        file.replace(run / "replay.npz")
    print(digest(run / "replay.npz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    export(args.run, args.data)
