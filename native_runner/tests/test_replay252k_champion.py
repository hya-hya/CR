"""公开动作监督、时机标签和移动端决策一致性。"""
import numpy as np
import torch

from fl_royale.on_device.python.replay_policy import Hog26Policy
from native_runner.training.replay252k import champion, neural, reinforcement, train
from tools.prepare_hog26_champion import signature


def test_swap_and_shift_deduplication():
    events = np.array([[3, 1, 213, 150], [2, 2, 1, 160], [1, 2, 0, 170]])
    other = events.copy()
    other[:, 1] = 3 - other[:, 1]
    other[:, 2] = 0
    other[:, 3] += 15
    assert signature(events) == signature(other)
    other[1, 3] += 1
    assert signature(events) != signature(other)


def test_wait_prefix_and_censored_tail():
    z = np.array([[2, 1, 4, 130], [3, 1, 6, 134], [4, 2, 7, 135], [8, 2, 9, 147]])
    table = train.pack(z, np.array([4]), True, "cpu")
    lane, pos, now, elapsed, label = champion.windows(table)
    assert lane.tolist() == [0]*3
    assert now.tolist() == [130, 135, 140]
    assert pos.tolist() == [1, 3, 3]
    assert elapsed.tolist() == [0, 0, 5]
    assert label.tolist() == [1., 0., 0.]
    assert torch.all(table[lane, pos, 6] <= now)


def test_neural_history_grid_gate_and_mobile():
    model = train.Policy(placement_memory=True, rotation_context=True, confidence=True).eval()
    heads = reinforcement.Heads().eval()
    head = neural.NeuralTactics(towers=True, sequence=True, champion=True)
    heads.tactics = head
    with torch.no_grad():
        for layer in (head.action, head.spatial, head.place[-1], model.placement.repeat):
            layer.weight.normal_(0, .03)
        weights = dict(model.named_parameters())
        data = {k: v.numpy() for k, v in (model.state_dict() | heads.state_dict()).items()}
        policy = Hog26Policy(dict(data, ids=np.arange(122)))
        policy.append(4, 2, 99, 133)
        policy.append(8, 1, 0, 154)
        board = np.zeros(82, np.int32)
        board[:6] = [175, 21, 3, 4, 5, 6]
        board[6:18] = [7200, 4100, 4100]*4
        cards = [3, 4, 6]
        b = torch.tensor([board.tolist()+[8]+[0]*7+[7]+[0]*7])
        h = torch.from_numpy(policy.h).view(1, -1)
        water = torch.tensor([[.65]])
        u = h + model.s.weight[2]
        age = torch.tensor(policy.age[2:]).long()
        base = model.card_scores(u, age)
        mask = torch.ones_like(base, dtype=torch.bool)
        mask[:, cards] = False
        scores, gate, _, ctx = head(b, water, h, base.masked_fill(mask, -torch.inf))
        previous = torch.tensor(policy.last_cell[2:])
        legal = torch.ones(1, 576, dtype=torch.bool)
        place = head.grid(ctx, u, previous, torch.tensor([4]), legal, weights)
        g, s, z = policy.scores(board, 65000, cards)
        np.testing.assert_allclose(g, gate[0].numpy()+heads.gate(torch.cat([h,water],1))[0,0].numpy(), atol=2e-5)
        np.testing.assert_allclose(s, scores[0, cards].numpy(), atol=2e-5)
        np.testing.assert_allclose(policy.grid(z,4).ravel(), place[0].numpy(), atol=2e-5)
        assert torch.equal(scores.isneginf(), mask)
        legal[:, 7:] = False
        assert torch.equal(head.grid(ctx, u, previous, torch.tensor([4]), legal, weights).isfinite(), legal)


def test_champion_winner_perspective_and_unsupported_cards():
    from native_runner.training.replay252k.hog26 import DECK
    from tools.prepare_hog26_champion import parse

    vocab = {name:i+2 for i, name in enumerate(DECK)}
    events = [dict(kind="play_card", card_key="hog-rider", replay_tick_20hz=200, side=side,
                   coordinates=dict(grid_cell_floor=dict(x=x, y=y)), source_index=i)
              for i, (side, x, y) in enumerate([("team", 1, 14), ("opponent", 16, 17)])]
    player = dict(deck=[dict(card_key=k+"-ev1" if i == 1 else k) for i,k in enumerate(DECK)],
                  tower_card=dict(card_key="tower-princess"))
    battle = dict(result="victory", team=dict(players=[player]), opponent=dict(players=[player]))
    data = dict(events=events, battle=battle)
    assert parse(data, vocab).tolist() == [[2,2,323,200],[2,1,254,200]]
    battle["result"] = "defeat"
    assert parse(data, vocab).tolist() == [[2,1,254,200],[2,2,323,200]]
    events[0]["card_key"] = "unknown"
    assert parse(data, vocab) == "unsupported_card"
    battle["result"] = "draw"
    assert parse(data, vocab) == "draw"


def test_champion_replaces_saturated_outputs_once():
    import pytest
    head = neural.NeuralTactics(towers=True, sequence=True)
    with torch.no_grad():
        head.spatial.weight.fill_(10.)
        head.action.bias.fill_(10.)
        head.place[-1].bias.fill_(-20.)
    head.enable_champion()
    scores = torch.randn(2, 124)
    scores[:, 40:] = -torch.inf
    board = torch.zeros(2, 98, dtype=torch.long)
    board[:, 0] = 130
    observed, gate, _, _ = head(board, torch.ones(2,1), torch.randn(2,192), scores)
    torch.testing.assert_close(observed, scores)
    assert torch.isfinite(gate).all() and not head.spatial.weight.count_nonzero()
    with pytest.raises(ValueError, match="重复初始化"):
        head.enable_champion()
