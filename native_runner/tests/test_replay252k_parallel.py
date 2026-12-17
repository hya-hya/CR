"""验证并行排程、尾批、双策略阵营以及增量因果编码。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_runner.tests.test_replay252k_duel import DECKS, RUNTIME
from native_runner.training.replay252k import batch_games, duel, round_games, volume


def test_parallel_schedule(tmp_path, monkeypatch):
    # 只检查排程，不连接设备或进行训练。
    batches = []
    players = {role: SimpleNamespace(model=role, heads=None, info={}) for role in ("hog", "general")}

    def play(actor, matches, update):
        batches.append(len(matches))
        games = []
        for match, owner in matches:
            game = dict(seed=match.seed, reason="native_draw", result=[0, 0], executed=2, ticks=300)
            if owner != -1:
                assert actor == [("general", None), ("hog", None)]
                assert (match.deck0, match.deck1)[owner] == duel.HOG
                game.update(hog_owner=owner, deck=(match.deck0, match.deck1)[1 - owner])
            games.append(game)
        fit = dict(steps=1, decisions=2 * len(matches), loss=1., kl=0., early_stop=False,
                   quality=dict(plays=2 * len(matches), scored=4 * len(matches), clipped=0, max_play_drift=0.,
                                max_wait_drift=0., max_gradient_norm=1., advantage_std=1.))
        return games, fit if update else None, {}

    monkeypatch.setattr(batch_games, "BatchActor", lambda width, participants: participants)
    arena = SimpleNamespace(width=round_games.PARALLEL["width"], play=play)
    rng = np.random.default_rng(17)
    args = (tmp_path, 1, volume.ARENA_GAMES, None, RUNTIME)
    ppo = round_games.ppo(*args, None, None, None, [], rng, np.array([2, 4, 6]), parallel=arena)
    cross = round_games.cross(*args, players, DECKS, rng, [], None, None, parallel=arena)
    assert batches == ([32] * 15 + [20]) * 2
    assert ppo["updates"] == 16 and ppo["matches"] == cross["matches"] == 500
    assert cross["transfer"] is None
    games = list(volume.read(tmp_path, cross["journal"], "duel-1.jsonl.gz"))
    assert len({g["seed"] for g in games}) == 250
    for a, b in zip(games[::2], games[1::2], strict=True):
        assert (a["hog_owner"], b["hog_owner"]) == (0, 1)
        assert (a["seed"], a["deck"]) == (b["seed"], b["deck"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.no_grad()
def test_incremental_causal_prefix():
    from native_runner.training.replay252k import batch_actor, model, reinforcement

    torch.manual_seed(123)
    policy = model.Policy().cuda().eval()
    lane = batch_actor.LanePolicy(4, policy, reinforcement.Heads().cuda())
    events = torch.zeros((4, 288, 6), device="cuda", dtype=torch.long)
    events[:, :, 0].random_(2, 124)
    events[:, :, 1].random_(1, 3)
    events[:, :, 5] = torch.arange(288, device="cuda")
    for i in range(0, 288, 2):
        hidden = batch_actor.incremental(policy, events[:, i:i+2], torch.full((4,), i, device="cuda"),
                                         lane.storage, lane.ticks)
        if i in (0, 30, 32, 126, 286):
            for size in (1, 2):
                length = torch.full((4,), i + size, device="cuda")
                expected = reinforcement.ops().policy(events[:, :i+size], length, lane.weights)[1]
                torch.testing.assert_close(hidden[:, size-1], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.no_grad()
def test_partner_stream_preserves_draws():
    from native_runner.training.replay252k import batch_actor, model, reinforcement

    class Serial(batch_actor.BatchActor):
        def _forward(self):
            return torch.cat([p.forward(x) for p, x in zip(self.policies, self.device.chunk(2), strict=True)])

    with torch.random.fork_rng():
        torch.manual_seed(42)
        players = [(model.Policy().cuda().eval(), reinforcement.Heads().cuda()) for _ in range(2)]
        outputs = []
        for cls in (Serial, batch_actor.BatchActor):
            actor = cls(32, players)
            torch.cuda.manual_seed(241)
            actor.start()
            actor.inputs[:, 1:4] = [1, 60000, 1]
            actor.inputs[:, 4:8] = [7, 24, 39, 100]
            actor.inputs[:, 268:] = 0x01010101
            records = []
            for i in range(40):
                actor.inputs[:, 0] = i + 1
                actor.inputs[:, 8] = i + 2
                records.append(actor.sample().copy())
            outputs.append((np.stack(records), torch.cuda.get_rng_state()))
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        assert torch.equal(outputs[0][1], outputs[1][1])


def test_delta_frames(tmp_path):
    import os
    from pathlib import Path
    import shlex
    import subprocess

    test = Path(__file__).with_name("replay252k_delta.cpp")
    binary = tmp_path / "delta_test"
    subprocess.run([*shlex.split(os.getenv("CXX", "c++")), "-std=c++17", str(test), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_learning_digest_checks_adam_and_weights():
    from tools.benchmark_replay252k_arena import state_digest

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones((1, 2))).sum().backward()
    opt.step()
    baseline = state_digest(model, opt)
    assert baseline == state_digest(model, opt)
    opt.state[model.weight]["exp_avg"].zero_()
    assert baseline != state_digest(model, opt)
    second = state_digest(model, opt)
    with torch.no_grad():
        model.bias.add_(1)
    assert second != state_digest(model, opt)
