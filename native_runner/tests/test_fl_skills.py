"""技能训练和端上推理必须共享合法动作、采样分数和落点分布。"""

import numpy as np
import pytest
import torch

from fl_royale.on_device.python import replay_policy, skill_policy
from native_runner.training.replay252k import skills
from tools import train_fl_skills as run


@pytest.mark.parametrize("ready,play", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("expanded", [False, True])
def test_mobile_logits(ready, play, expanded):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        network = skills.Forms(expanded=expanded).eval()
        if expanded:
            network.decision_residual[-1].reset_parameters()
            network.place_residual[-1].reset_parameters()
        for layer in (network.decision, network.place[-1]):
            layer.reset_parameters()
    policy = object.__new__(replay_policy.Hog26Policy)
    policy.w = {"forms." + k: v.numpy() for k, v in network.state_dict().items()}
    policy.expanded = skill_policy.has_residuals(policy.w)
    assert policy.expanded is expanded
    compare(policy, network, ready, play)


@torch.inference_mode()
def compare(policy, net, ready, play):
    rng = np.random.default_rng(331)
    board = np.array([1600, 70, 2, 54, 123, 87], np.int32)
    extra = rng.integers(0, 5000, size=112, dtype=np.int32)
    extra[:16] = [1, 0, 2, 0, 2, 123, 6, 4, 1, 3400, 13200, 500, 940, 3, 0, ready]
    cards = [123, 2, 54] if play else []
    scores = np.full(124, -np.inf, np.float32)
    if play:
        scores[cards] = (1.9, -2.3, 4.5)
    context = rng.standard_normal(64).astype(np.float32)
    gate = np.float32(-2.7)
    joint, z, hand = skill_policy.scores(policy, board, extra, cards, gate, scores[cards], context)
    ref, _, encoding, embedding = net(*(torch.as_tensor(x)[None] for x in (
        board, extra, context, gate, scores, np.float32(0))))
    np.testing.assert_allclose(ref[0].numpy(), joint, atol=1e-5, rtol=1e-5)
    assert np.isfinite(joint[1]) == ready
    assert np.isfinite(joint).sum() == 1 + ready + len(cards)
    for card in cards:
        slot = int(np.where(board[2:] == card)[0][0])
        grid = net.grid(encoding, embedding, torch.tensor(board)[None], torch.tensor([card]))
        np.testing.assert_allclose(grid[0].numpy(), skill_policy.placement(policy, z, hand, slot).ravel(),
                                   atol=1e-5, rtol=1e-5)


def test_native_source():
    deck = run.HOG[0]
    cards = {c: i + 2 for i, c in enumerate(deck)}
    controller = dict(actionDataGlobalId=1171272209, actionDataName="Musketeer_hero_Ability",
                      selectedCharacterDataGlobalId=130283371, elixirCost=3, buttonState=2,
                      remainingChargesRaw=1, remainingCooldownMs=0, championObjectIds=[5000010])
    hero = dict(owner=1, hp=110, maxHp=980, x=2800, y=3230, cardId=deck[1],
                nativeObjectId=5000010, dataGlobalId=130283371)
    own = dict(hand=[dict(handIndex=0, cardParameter=1)], elixirRaw=30000, abilityRuntime=[controller])
    raw = dict(players=[{}, own], objects=[hero])
    def read():
        return skill_policy.features(raw, cards, deck, ())
    extra, oid = read()
    assert oid == 5000010 and list(extra[9:13]) == [2800, 3230, 110, 980] and extra[16] == 110
    own["elixirRaw"] = 29999
    assert read()[1] is None
    own["elixirRaw"] = 30000
    for key, value in [("remainingCooldownMs", 1), ("buttonState", 1), ("remainingChargesRaw", 0),
                       ("championObjectIds", []), ("championObjectIds", [5000010, 5000011])]:
        own["abilityRuntime"] = [dict(controller, **{key: value})]
        assert read()[1] is None
    own["abilityRuntime"] = None
    assert read()[1] is None
    own["abilityRuntime"] = [controller]
    hero["hp"] = 0
    assert read()[1] is None


def test_cross_schedule(monkeypatch):
    monkeypatch.setattr(run.duel, "pool", lambda cards: [tuple(run.EVO[(i+j)%43] for j in range(8))
                                                       for i in range(43)])
    games = run.schedule([], 1)
    assert len(games) == 1024
    seen = set()
    for (a, left), (b, right) in zip(games[::2], games[1::2], strict=True):
        assert (left, right) == (0, 1) and a.seed == b.seed
        assert a.deck0 == b.deck1 and a.deck1 == b.deck0
        assert a.deck0_form_availability == b.deck1_form_availability
        seen.add(a.deck0[0])
    assert seen == set(run.EVO)
    assert len({m.seed for m, _ in games}) == 512
    assert not {m.seed for m, _ in run.schedule([], 0)} & {m.seed for m, _ in games}


def test_skill_schedule_and_evaluation(monkeypatch):
    from tools import evaluate_fl_skills as evaluation
    from tools.fl_skills_report import NAMES
    assert set(NAMES) == set(run.EVO)
    monkeypatch.setattr(run.duel, "pool", lambda cards: [tuple(run.EVO[(i+j)%43] for j in range(8))
                                                       for i in range(43)])
    seeds = set()
    for k in (0, 1, 10, 11, 194, 195):
        a = run.schedule([], k)
        assert len(a) == run.WIDTH
        assert {m.deck0[0] for m, o in a if o != 1} == set(run.EVO)
        assert all(len(set(m.deck0)) == len(set(m.deck1)) == 8 for m, _ in a)
        assert sum((m.deck0 if o != 1 else m.deck1) == run.HOG[0] for m, o in a) == 512
        seeds.update(m.seed for m, _ in a)
    for index in (0, 1):
        ms = evaluation.fixtures([], index)
        assert not seeds.intersection(m.seed for m, _ in ms)
        seeds.update(m.seed for m, _ in ms)
        assert {m.deck0[0] for m, _ in ms} == (set(run.EVO) if index else {run.HOG[0][0]})
        assert all(m.deck0 == m.deck1 for m, _ in ms)
        games = [dict(seed=m.seed, native=dict(result_raw=1), hog_owner=o, result=[-1, 1],
                      skills=[[0]*5, [0]*5]) for m, o in ms]
        report = evaluation.summarize(ms, games)
        assert report["wins"] == report["losses"] == 512 and report["paired_net"] == 0
        games[1]["hog_owner"] = 0
        with pytest.raises(ValueError):
            evaluation.summarize(ms, games)


def test_compact_skill_rows_keep_wait_cast_and_placement():
    from native_runner.training.replay252k import batch_games, neural, reinforcement as rl, tactics
    from native_runner.training.replay252k.model import Policy

    torch.manual_seed(83)
    model = Policy(placement_memory=True)
    heads = rl.Heads()
    heads.forms = skills.Forms()
    heads.tactics = neural.NeuralTactics(towers=True, sequence=True, champion=True)
    history = np.zeros((2, 2, 6), np.int32)
    history[:, 1] = [5, 2, 16, 8, 1, 1]
    info = np.zeros((6, 9 + tactics.BOARD + skills.EXTRA), np.int32)
    info[:, 0] = [0, 0, 0, 1, 1, 1]
    info[:, 1] = [0, 0, 1, 0, 1, 1]
    info[:, 2:7] = [50000, 2, 3, 4, 5]
    info[:, 7] = [0, 5, 1, 5, 1, 0]
    info[:, 8] = [0, 15, 0, 15, 0, 0]
    info[:, 9:15] = [180, 20, 2, 3, 4, 5]
    info[:, 15:27] = 4000
    info[:, 9 + tactics.BOARD + 15] = 1
    memory = np.zeros((4, 248), np.int32)
    memory[1::2, 5] = 1
    memory[1::2, 129] = 16
    stats = np.zeros((6, 5))
    lookup = np.array([[0,-1], [0,0], [1,-1], [2,1], [3,-1], [3,-1]], np.int32)
    legal = np.zeros((6, 576), np.uint8)
    legal[1, 10:30] = 1
    legal[3, 15:40] = 1
    arrays = history, info, np.array([0, 3, 6]), stats, legal[[1, 3]]

    def score(reference):
        batch = batch_games.TrainingBatch(model, arrays)
        if reference:
            # 与手工逐决策轮转表独立对照。
            dense = torch.zeros((2, 2, 248), dtype=torch.int32)
            dense[batch.lanes.long(), batch.positions] = torch.tensor(memory[lookup[:, 0]])
            batch.ages, batch.previous = dense.split(124, -1)
        group = next(batch.groups(None, 2))
        logp, value = batch.score(heads, *group)
        assert torch.isfinite(logp).all() and torch.isfinite(value).all()
        gradients = torch.autograd.grad((logp + value).sum(), (model.emb[0].weight, heads.forms.decision.weight,
                                                                heads.forms.place[-1].weight))
        return logp, value, gradients

    torch.testing.assert_close(score(False), score(True), atol=0., rtol=0.)
    with pytest.raises(ValueError, match="落点索引"):
        batch_games.TrainingBatch(model, (*arrays[:-1], arrays[-1][:1]))
