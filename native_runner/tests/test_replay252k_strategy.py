"""速猪专精的时机、轮转偏好和落点可学习性。"""

from copy import deepcopy
import json

import pytest
import torch
from torch.nn import functional as F

from native_runner.training.replay252k import hog26, quality, reinforcement as rl
from native_runner.training.replay252k.model import D, Policy


@torch.no_grad()
def historical_fixture(model, heads, cards, parent, *, specialist):
    """重建旧版测试夹具，不供训练器调用。"""
    if parent is not None and "hog26_prior" in parent:
        if parent["hog26_prior"] != hog26.PRIOR:
            raise ValueError("未知速猪初始化配方")
        return dict(hog26_prior=hog26.PRIOR, hog26_prior_applied=False)
    if not specialist:
        return {}

    ids = [cards.index(key) + 1 for key in hog26.DECK]
    bias = model.card[2].bias
    hidden, output = model.other[0], model.other[2]
    # 选择对原输出影响最小的八个单元。求卡牌嵌入的对偶向量，
    # 使中心化后的八种输入对各自单元的预激活为 3，其余为 -3。
    embedding = model.c.weight[ids].double()
    projection = torch.linalg.pinv(embedding).T
    if not torch.allclose(embedding @ projection.T, torch.eye(len(ids), device=embedding.device,
                                                            dtype=embedding.dtype)):
        raise ValueError("速猪卡牌嵌入无法独立校准")
    units = output.weight.norm(dim=0).argsort()[:len(ids)]
    center = model.s.weight[2] + model.net[-1].bias
    hidden.weight[units] = projection.to(hidden.weight) * 6
    hidden.bias[units] = -3 - hidden.weight[units] @ center
    output.weight[:, units] = 0
    for key, card, unit in zip(hog26.DECK, ids, units, strict=True):
        offset, x, y, gain = hog26.PRIOR["cards"][key]
        bias[card] += offset
        # other 的前 32 项预测时间间隔，之后是 576 格落点。
        output.weight[32 + 18 * y + x, unit] = gain / 3

    # 采集和 PPO 重打分均输入圣水 / 10。历史项从零开始，随后与斜率一起学习。
    heads.gate.weight.zero_()
    heads.gate.weight[0, -1] = 10 * hog26.PRIOR["slope"]
    heads.gate.bias.fill_(-hog26.PRIOR["reserve"] * hog26.PRIOR["slope"])
    return dict(hog26_prior=hog26.PRIOR, hog26_prior_applied=True)


def test_legacy_checkpoint_fixture_matches_original_calibration():
    cards = ["<技能>", "knight", *reversed(hog26.DECK)]
    ids = [cards.index(key) + 1 for key in hog26.DECK]
    model, heads = Policy(), rl.Heads()
    before = deepcopy(model.state_dict())
    assert not historical_fixture(model, heads, cards, None, specialist=False)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert heads.gate.bias.item() == -2

    info = historical_fixture(model, heads, cards, {}, specialist=True)
    assert info["hog26_prior_applied"]
    expected = torch.zeros_like(model.card[2].bias)
    expected[ids] = expected.new_tensor([9, -4, 3, 1, 6, 5, -6, -3])
    torch.testing.assert_close(model.card[2].bias - before["card.2.bias"], expected)
    elixir = torch.tensor([2., 3., 4., 4.15, 4.5, 5., 9., 10.])
    h = torch.randn(8, D)
    gate = heads.gate(torch.cat((h, elixir[:, None] / 10), 1)).flatten()
    torch.testing.assert_close(gate, 8 * (elixir - 4.15), atol=1e-5, rtol=1e-5)

    x = model.s.weight[2] + model.net[-1].bias + model.c.weight[ids]
    units = before["other.2.weight"].norm(dim=0).argsort()[:8]
    targets = torch.tensor([17*18+1, 17*18+3, 17*18+3, 18*18+3, 24*18+7, 20*18+9, 7*18+3, 17*18+3])
    output = model.other[2].weight[:, units]
    assert torch.count_nonzero(output) == 8
    assert torch.equal(output.argmax(0), targets + 32)
    torch.testing.assert_close(model.other[0](x)[:, units], 6 * torch.eye(8) - 3)

    # 反向传播并更新后，再次续训不得重置学到的时机或累加偏置。
    loss = F.softplus(-gate).mean() + F.cross_entropy(model.card(h), torch.tensor(ids))
    loss = loss + F.cross_entropy(model.other(x)[:, 32:], targets.roll(1))
    loss.backward()
    for p in (heads.gate.weight, model.card[2].bias, model.other[0].weight, model.other[2].weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    torch.optim.SGD([*model.parameters(), *heads.parameters()], lr=.01).step()
    saved = deepcopy([model.state_dict(), heads.state_dict()])
    for specialist in (True, False):
        inherited = historical_fixture(model, heads, cards, info, specialist=specialist)
        assert inherited["hog26_prior_applied"] is False
        for module, state in zip((model, heads), saved, strict=True):
            assert all(torch.equal(v, state[k]) for k, v in module.state_dict().items())


def test_strategy_recipe_roundtrip_and_rejection(tmp_path):
    key = dict(hog26_prior=hog26.PRIOR, hog26_prior_applied=True)
    row = {"train_recipe": json.loads(json.dumps(dict(key, hog26_only=True)))}
    quality.verify(tmp_path, row, key, {})
    quality.verify(tmp_path, {}, {}, {})
    for bad in ({}, dict(key, hog26_prior_applied=False), dict(key, hog26_prior={})):
        with pytest.raises(ValueError, match="速猪初始化"):
            quality.verify(tmp_path, row, bad, {})
    row["train_recipe"]["hog26_prior"]["cards"]["cannon"][1] += 1
    with pytest.raises(ValueError, match="速猪初始化"):
        quality.verify(tmp_path, row, key, {})


def test_degenerate_card_embeddings_rejected_before_writing():
    model, heads = Policy(), rl.Heads()
    with torch.no_grad():
        model.c.weight.zero_()
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="卡牌嵌入"):
        historical_fixture(model, heads, ["<技能>", *hog26.DECK], {}, specialist=True)
    assert heads.gate.bias.item() == -2
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_legacy_calibrated_checkpoint_cannot_export_for_mobile(tmp_path):
    from native_runner.training.replay252k import export, neural, tactics

    legacy = dict(hog26_tactics=dict(recipe=tactics.RECIPE), hog26_prior=hog26.PRIOR)
    disguised = dict(legacy, hog26_tactics=dict(recipe=neural.RECIPE))
    for state in (legacy, disguised):
        with pytest.raises(ValueError, match="旧人工校准"):
            export.write_mobile_weights(state, tmp_path / "replay.npz", tactics=True)
    assert not (tmp_path / "replay.npz").exists()


def test_mobile_hog_rejects_legacy_schema():
    import numpy as np
    from fl_royale.on_device.python.replay_policy import Hog26Policy

    # 拒绝发生在首次前向之前；构造器不能静默接入旧局势头。
    with pytest.raises(ValueError, match="旧人工校准"):
        Hog26Policy({"ids": np.arange(122), "tactics.history.weight": np.zeros((16, 192))})
