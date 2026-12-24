"""人工参数只能作为历史证据，不能进入新训练或部署。"""

import pytest
import torch

from native_runner.training.replay252k import export, neural, quality, reinforcement as rl, tactics


def test_neutral_gate_and_unchanged_parent():
    heads = rl.Heads()
    assert torch.equal(heads.gate(torch.randn(16, 193)), torch.zeros(16, 1))
    with torch.no_grad():
        heads.gate.weight.normal_()
        heads.gate.bias.normal_()
    before = {key: value.clone() for key, value in heads.state_dict().items()}
    neural.initialize(heads, {}, "a" * 64, "b" * 64)
    for key, value in before.items():
        torch.testing.assert_close(heads.state_dict()[key], value)
    assert not heads.tactics.spatial.weight.count_nonzero()
    assert not heads.tactics.action.bias.count_nonzero()
    assert not heads.tactics.place[-1].bias.count_nonzero()


@pytest.mark.parametrize("state", [
    {"hog26_prior": {}}, {"hog26_prior_applied": False},
    {"metrics": {"train_recipe": {"hog26_prior": {}}}},
    {"hog26_tactics": {"recipe": neural.RECIPE, "warm_sha256": "a" * 64}},
    {"hog26_tactics": {"recipe": tactics.PACE_RECIPE}},
])
def test_legacy_checkpoint_rejected_before_training_or_export(tmp_path, state):
    heads = rl.Heads()
    with pytest.raises(ValueError):
        neural.initialize(heads, state, "a" * 64, "b" * 64)
    assert not hasattr(heads, "tactics")
    with pytest.raises(ValueError):
        export.write_mobile_weights(state, tmp_path / "replay.npz", tactics="hog26_tactics" in state)
    assert not (tmp_path / "replay.npz").exists()


def test_unknown_historical_calibration_rejected(tmp_path):
    key = dict(hog26_prior={}, hog26_prior_applied=True)
    with pytest.raises(ValueError, match="速猪初始化"):
        quality.verify(tmp_path, {"train_recipe": dict(key, hog26_only=True)}, key, {})


def test_mobile_hog_rejects_legacy_schema():
    import numpy as np
    from fl_royale.on_device.python.replay_policy import Hog26Policy

    # 拒绝发生在首次前向之前；构造器不能静默接入旧局势头。
    with pytest.raises(ValueError, match="旧人工校准"):
        Hog26Policy({"ids": np.arange(122), "tactics.history.weight": np.zeros((16, 192))})


def test_no_synthetic_gate_for_frozen_or_exported_models(tmp_path):
    assert not neural.eligible_opponent({})
    with pytest.raises(ValueError, match="出牌门"):
        export.write_mobile_weights({}, tmp_path / "missing.npz")
    state = dict(rl_recipe=rl.RECIPE, rl_heads=rl.Heads().state_dict(), hog26_prior_applied=False)
    assert not neural.eligible_opponent(state)
    with pytest.raises(ValueError, match="旧人工校准"):
        rl.restore(state)


def test_reward_recipe_keeps_historical_evidence():
    assert rl.RECIPE["shaping_beta"] == 0
    assert rl.V2_RECIPE["shaping_beta"] == .05
    heads = rl.Heads()
    with torch.no_grad():
        heads.gate.weight.normal_()
    for recipe in rl.RECIPES:
        restored = rl.restore(dict(rl_recipe=recipe, rl_heads=heads.state_dict()))
        torch.testing.assert_close(restored.gate.weight, heads.gate.weight)


def test_mobile_gate_matches_training_and_controls_play(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from fl_royale.on_device.python.replay_policy import ReplayPolicy
    from native_runner.training.replay252k.model import Policy

    heads = rl.Heads()
    with torch.no_grad():
        heads.gate.weight.normal_()
    state = dict(rl_heads=heads.state_dict(), rl_recipe=rl.RECIPE, data_sha256=export.DATA_SHA,
                 cards=["<技能>", *range(122)], weights=Policy().state_dict())
    monkeypatch.setattr(export, "resolve_native_card", lambda k: SimpleNamespace(card_id=k))
    path = tmp_path / "mobile.npz"
    export.write_mobile_weights(state, path)
    with np.load(path) as archive:
        mobile = ReplayPolicy(archive)
    x = torch.cat((torch.from_numpy(mobile.h), torch.tensor([.65])))
    assert mobile.scores(None, 65000, [2])[0] == pytest.approx(heads.gate(x).item(), abs=1e-5)
    candidates = SimpleNamespace(mask=np.array([[True]]), variant=np.array([[0]]), cost=np.array([[2]]),
                                 elixir=[7], placement=np.zeros((1, 1, 576), bool),
                                 visible_card_vocab_id=np.array([[0]]), uid=np.array([[7]]))
    candidates.placement[0, 0, 117] = True
    adapter = SimpleNamespace(batch=SimpleNamespace(candidates=candidates), tensorizer=SimpleNamespace(
        catalog=SimpleNamespace(raw_card_id=int), perspective=SimpleNamespace(flip_x=False, flip_y=False)))
    mobile.rng = np.random.default_rng(17)
    board = (130, 130, 2, 3, 4, 5)
    mobile.w["gate.weight"].fill(0)
    mobile.w["gate.bias"].fill(-60)
    assert not mobile.decide(adapter, board, 100000)["gate"]
    mobile.w["gate.bias"].fill(60)
    assert not mobile.decide(adapter, board, 19999)["gate"]
    assert mobile.decide(adapter, board, 20000)["target_cell"] == [117, -1]
