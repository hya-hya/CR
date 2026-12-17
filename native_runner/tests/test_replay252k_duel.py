"""对战双方、分组换边、出牌核验和异策略更新契约。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_runner.contracts import ActionMaskV1, EventV1, ObservationTier, ObservationV1, TerminalV1
from native_runner.training.replay252k import duel, reinforcement as rl
from native_runner.training.replay252k.model import Policy

CARDS = ["<技能>", *rl.DECK, "knight", "archers", "arrows", "goblins"]
EXTRA = tuple(rl.resolve_native_card(k).card_id for k in CARDS[-4:])
DECKS = [EXTRA + duel.HOG[:4], EXTRA + duel.HOG[4:]]
RUNTIME = "a" * 64


class Arena:
    """仅验证训练接口的内存记录，不写正式报告。"""

    def __init__(self):
        self.native = SimpleNamespace(verify_training_result=lambda: RUNTIME)
        self.matches = []
        self.drift = False

    def state(self, events=(), terminal=None):
        observations = {}
        for owner, deck in enumerate(self.decks):
            slots = {str(i): dict(visible_card_id=deck[i], row_major=[[True] * 18 for _ in range(32)])
                     for i in range(2)}
            mask = ActionMaskV1(hand_slots=(True, True, False, False), placement_masks=slots,
                                reasons={"effective_elixir": 10})
            observations[owner] = ObservationV1(tier=ObservationTier.FAIR, owner=owner, tick=self.tick,
                                                action_mask=mask, terminal=terminal or TerminalV1(), events=events)
        return observations

    def reset(self, match_config, **kwargs):
        self.tick = 90
        self.decks = match_config.deck0, match_config.deck1
        self.matches.append(match_config)
        return self.state(), {}

    def step(self, commands, **kwargs):
        self.tick += 5
        events = []
        for owner, cmd in commands.items():
            x, y = cmd.target_grid
            if self.drift:
                x = (x + 1) % 18
            events.append(EventV1(self.tick, "action_executed", owner=owner,
                                  data={"requested_tick": self.tick - 5}, card_id=self.decks[owner][cmd.hand_slot],
                                  position=(x * 1000 + 500, y * 1000 + 500)))
        end = self.tick == 100
        terminal = TerminalV1(True, 0, (1., -1.), "test", self.tick) if end else None
        return (self.state(events, terminal), {0: float(end), 1: -float(end)},
                {"__all__": end}, {"__all__": False}, {})


def entrant(role):
    heads = rl.Heads().requires_grad_(False)
    heads.gate.bias.fill_(30.)
    return duel.Entrant(Policy().requires_grad_(False), heads,
                        dict(role=role, sha256=("a" if role == "general" else "b") * 64, joint=.1, loss=4.))


def test_duel_updates_only_learner_and_checks_receipts(monkeypatch):
    torch.manual_seed(71)
    players = {role: entrant(role) for role in ("general", "hog")}
    arena = Arena()
    learner = Policy()
    opt = torch.optim.AdamW(learner.parameters(), lr=1e-6, weight_decay=0.)
    before = learner.emb[0].weight.detach().clone()
    calls = []
    # C++ 前向直接使用参数，按实际传入算子的权重核对换边顺序。
    policy = rl.ops().policy
    roles = {p.model.emb[0].weight: role for role, p in players.items()}

    def track(history, lengths, weights):
        if weights["emb.0.weight"] in roles:
            calls.append(roles[weights["emb.0.weight"]])
        return policy(history, lengths, weights)

    monkeypatch.setattr(rl.ops(), "policy", track)
    args = arena, RUNTIME, players, DECKS, 2, np.random.default_rng(17), CARDS, learner, opt
    report = duel.run(*args)
    duel.validate(report, RUNTIME, 2, DECKS)
    assert report["hog_wins"] == report["general_wins"] == 2
    assert report["transfer"]["plays"] == 16
    assert not torch.equal(before, learner.emb[0].weight)
    assert all(p.grad is None for player in players.values() for p in player.heads.parameters())
    assert calls == ["hog", "general", "hog", "general", "general", "hog", "general", "hog"] * 2
    for first, second in zip(arena.matches[::2], arena.matches[1::2]):
        assert first.deck0 == second.deck1 == duel.HOG
        assert first.deck1 == second.deck0 and first.seed == second.seed
    for field, value in [("seed", -1), ("hog_owner", 0), ("executed", 0), ("reason", "")]:
        broken = deepcopy(report)
        broken["games"][1][field] = value
        with pytest.raises(ValueError):
            duel.validate(broken, RUNTIME, 2, DECKS)
    with pytest.raises(ValueError):
        duel.validate(dict(report, transfer=None), RUNTIME, 2, DECKS)
    arena.drift = True
    with pytest.raises(ValueError, match="落点"):
        duel.run(*args)


def test_rank_by_role_and_validation_only():
    rows = [dict(role=role, sha256=str(i), joint=j, loss=loss, test=1-j)
            for i, (role, j, loss) in enumerate([("hog", .09, 4.), ("general", .08, 5.),
                                                  ("hog", .1, 4.1), ("general", .08, 4.9)])]
    pair = duel.pick(rows)
    assert pair["general"] == rows[3] and pair["hog"] == rows[2]
    with pytest.raises(ValueError):
        duel.pick(rows[:1])
    with pytest.raises(ValueError):
        duel.schedule(DECKS, 1, np.random.default_rng(1))
