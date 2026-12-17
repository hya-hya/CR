"""中断恢复必须保留两侧对局、随机采样、参数和优化器。"""

import numpy as np
import pytest
import torch

from native_runner.tests.test_replay252k_duel import CARDS, DECKS, RUNTIME, Arena, entrant
from native_runner.training.replay252k import reinforcement as rl
from native_runner.training.replay252k import round_games
from native_runner.training.replay252k.model import Policy
from native_runner.training.replay252k.progress import Progress


def run(out, arena, resume):
    torch.manual_seed(71)
    model, heads = Policy(), rl.Heads()
    heads.gate.bias.data.fill_(30.0)
    players = {role: entrant(role) for role in ("general", "hog")}
    ppo = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=1e-6)
    duel = torch.optim.AdamW(model.parameters(), lr=1e-6)
    modules = {"model": model, "heads": heads, "ppo": ppo, "duel": duel}
    progress = Progress(out, {"offline": False}, modules, resume=resume)
    a = round_games.ppo(
        out,
        1,
        9,
        arena,
        RUNTIME,
        model,
        heads,
        ppo,
        CARDS,
        np.random.default_rng(22),
        torch.tensor([42.0, 9.0, 2.0]),
        progress=progress,
    )
    b = round_games.cross(
        out, 1, 9, arena, RUNTIME, players, DECKS, np.random.default_rng(23), CARDS, model, duel, progress=progress
    )
    return a, b, {k: v.state_dict() for k, v in modules.items()}


def test_resume_complete_updates_and_partial_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", torch.set_rng_state)
    ref = tmp_path / "reference"
    ref.mkdir()
    expected = run(ref, Arena(), False)
    arena = Arena()
    pause = tmp_path / "PAUSE"
    pause.touch()
    with pytest.raises(SystemExit):
        run(tmp_path, arena, False)
    assert len(arena.matches) == 4
    with (tmp_path / "ppo-1.jsonl.gz").open("ab") as stream:
        stream.write(b"partial")
    for count in (8, 9, 17, 18):
        with pytest.raises(SystemExit):
            run(tmp_path, arena, True)
        assert len(arena.matches) == count
    pause.unlink()
    actual = run(tmp_path, arena, True)
    assert len(arena.matches) == 18
    assert expected[:2] == actual[:2]
    torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
    with pytest.raises(ValueError, match="配方"):
        Progress(tmp_path, {"offline": True}, {}, resume=True)
    (tmp_path / "arena-progress.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="摘要"):
        run(tmp_path, arena, True)
