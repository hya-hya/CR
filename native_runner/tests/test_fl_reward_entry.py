"""只用临时目录检查 FL Royale 单轮启动、停训和断点隔离。"""

from types import SimpleNamespace

import pytest

from fl_royale import train_rewards as entry
from fl_royale.hog26_deck import DECK
from fl_royale.reward_audit import empty_side
from fl_royale.reward_match import OPPONENTS, match_digest, opponent_for, score_summary


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    root = tmp_path / "training"
    root.mkdir()
    (tmp_path / "continued").mkdir()
    (tmp_path / "continued/run.lock").touch()
    model = tmp_path / "parent.pt"
    model.write_bytes(b"fixture")
    sha = entry.digest(model)
    student = SimpleNamespace(checkpoint=model, replay_sha256=sha, verify=lambda: None)
    teacher = SimpleNamespace(checkpoint=model, sha256=sha, verify=lambda: None)
    catalog = SimpleNamespace(select=lambda name=None: teacher if name else student)
    monkeypatch.setattr(entry, "local_catalog", lambda: catalog)
    monkeypatch.setattr(entry.shutil, "disk_usage", lambda _: SimpleNamespace(free=8 * 2**30))
    monkeypatch.setattr(entry.subprocess, "run", lambda *_a, **_k: pytest.fail("不应启动采集"))
    entry.write(root / "origin.json", {"architecture": entry.ARCHITECTURE, "student_sha": sha, "teacher_sha": sha})
    return root


@pytest.mark.parametrize("marker", ["STOP-TRAINING", "PAUSE"])
def test_paused_entry_only_reads(run_dir, marker):
    (run_dir / marker).write_text("11:27")
    before = {p: p.read_bytes() for p in run_dir.iterdir()}
    assert entry.run(run_dir, check=True)["stopped"] == [marker]
    with pytest.raises(InterruptedError):
        entry.run(run_dir)
    assert before == {p: p.read_bytes() for p in run_dir.iterdir()}


@pytest.mark.parametrize("flag", ["--host", "--port", "--bridge-port", "--worlds"])
def test_training_entry_has_no_network_or_batch_size_switch(run_dir, monkeypatch, flag):
    import sys

    monkeypatch.setattr(sys, "argv", ["train_rewards", str(run_dir), flag, "256"])
    monkeypatch.setattr(entry, "run", lambda *_a, **_k: pytest.fail("旧参数不应进入训练入口"))
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


def test_recovery_preserves_unfinished_attempt(run_dir):
    folder = run_dir / "round-0001"
    candidate = folder / "batch-1024/candidate.pt"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"fixture")
    sha = entry.digest(candidate)
    entry.write(folder / "recovered.json", {"matches_verified": 1024, "audit": {"checkpoint_sha": sha}})
    entry.write(
        run_dir / "rounds.json",
        [
            {
                "round": 1,
                "games": 1024,
                "passed": False,
                "candidate": str(candidate),
                "updated": False,
                "scored_sha": sha,
            }
        ],
    )
    (run_dir / "round-0002").mkdir()
    entry.write(run_dir / "round-0002.interface.json", {"old": True})
    info = entry.run(run_dir, check=True)
    assert info["completed"] == 1 and info["parent"] == sha
    assert info["next_output"] == str(run_dir / "round-0002-attempt-02")
    assert info["transport"] == "batch_request_into"
    assert entry.read(run_dir / "round-0002.interface.json") == {"old": True}
    candidate.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        entry.run(run_dir, check=True)


def test_single_worker_and_version_guard(run_dir, monkeypatch):
    calls = []
    source = run_dir.parent / "source.py"
    source.write_text("# 启动版")
    monkeypatch.setattr(entry, "SOURCES", (str(source),))

    def change_source(command, **kwargs):
        calls.append(command)
        source.write_text("# 改动")

    monkeypatch.setattr(entry.subprocess, "run", change_source)
    with pytest.raises(RuntimeError, match="源码"):
        entry.run(run_dir)
    assert len(calls) == 1
    assert not (run_dir / "rounds.json").exists()
    assert entry.read(run_dir / "status.json")["stage"] == "未完成"


@pytest.mark.parametrize("changed", [False, True])
def test_collect_one_complete_batch(run_dir, monkeypatch, changed):
    calls = []

    def collect(command, **kwargs):
        calls.append(command)
        out = command[command.index("--out") + 1]
        seed = int(command[command.index("--seed") + 1])
        games, batch = out / "reward-games", out / "batch-1024"
        games.mkdir(parents=True)
        batch.mkdir()
        side = {
            **empty_side(),
            "requests": [130],
            "queued": [[130, 132, DECK[0]]],
            "plays": [[132, 130, DECK[0]]],
            "targets": [16],
            "rejected": [],
        }
        proof = {"sides": [side, side], "max_hp": [100] * 6, "tower_hp": [[0, [100] * 6]]}
        if changed:
            proof["tower_hp"].append([148, [100, 50, 100, 100, 100, 100]])
        results = []
        for i in range(1024):
            name = opponent_for(i)
            card = OPPONENTS[name][0][0]
            other = dict(side, queued=[[130, 132, card]], plays=[[132, 130, card]])
            proof["sides"] = [side, other] if i % 2 == 0 else [other, side]
            results.append({"result": "loss", "opponent": name, "student_owner": i % 2})
            _, _, shaping = entry.tower_deltas({"terminal_tick": 200, "student_owner": i % 2, "audit": proof})
            entry.write(
                games / f"{i:04d}.json",
                {
                    "generation": i + 1,
                    "initial_tick": 0,
                    "first_frame": 5,
                    "seed": seed + i * 7919,
                    "student_owner": i % 2,
                    "winner": 1 - i % 2,
                    "result_raw": 1 - i % 2,
                    "result": "loss",
                    "ticks": 200,
                    "terminal_tick": 200,
                    "opponent": name,
                    "match_sha256": match_digest(seed + i * 7919, i % 2, name),
                    "rejected": [],
                    "reward": -1,
                    "windows": 14,
                    "decisions": 10,
                    "boundary_checks": 0,
                    "boundary_changes": 0,
                    "trained_decisions": 10,
                    "placement_decisions": 1,
                    "sampled_cells": [[130, 16 if i % 2 else 559]],
                    "audit": proof,
                    "crowns": [0, 0],
                    "parity": [
                        {
                            "tick": 130,
                            "rows": 1,
                            "joint_max": 0.0,
                            "grid_max": 0.0,
                            "context_max": 0.0,
                            "probability_max": 0.0,
                        }
                    ],
                    "shaping": shaping,
                },
            )
        candidate = batch / "candidate.pt"
        candidate.write_bytes(b"changed" if changed else b"fixture")
        mobile = batch / "candidate-mobile.npz"
        mobile.write_bytes(b"mobile")
        sha = entry.digest(run_dir.parent / "parent.pt")
        norm = 0.01 if changed else 0.0
        inputs = dict(entry.training_inputs(sha, sha), seed=seed)
        entry.write(out / "inputs.json", inputs)
        entry.write(
            batch / "report.json",
            {
                **inputs,
                "reward": entry.REWARD,
                "training_games": 1024,
                "wins": 0,
                "draws": 0,
                "losses": 1024,
                "timing": {
                    "student_windows": 14336,
                    "teacher_views": 22528,
                    "decision_windows": 22,
                    "boundary_checks": 0,
                    "boundary_changes": 0,
                    "student_scored_windows": 10240,
                    "parity_rows": 1024,
                    "joint_max": 0.0,
                    "grid_max": 0.0,
                    "context_max": 0.0,
                    "probability_max": 0.0,
                },
                "schema": entry.RECIPE,
                "decisions": 10240,
                "trained_decisions": 10240,
                "baseline": {
                    "groups": 32,
                    "windows": 14336,
                    "owner_mse": 0.0,
                    "state_mse": 0.0,
                    "by_opponent": {
                        name: {
                            "groups": 32,
                            "windows": 7168 if name == "hog26" else 1792,
                            "owner_mse": 0.0,
                            "state_mse": 0.0,
                        }
                        for name in OPPONENTS
                    },
                },
                "placement_decisions": 1024,
                "updated": changed,
                "by_opponent": score_summary(results),
                "interface": entry.summarize(
                    [{"audit": proof, "student_owner": i % 2, "terminal_tick": 200} for i in range(1024)]
                ),
                "gradient_norm": norm,
                "decision_norm": 0.0,
                "placement_norm": norm,
                "rounding_l2": 0.0,
                "proposed_l2": norm * entry.STEP,
                "terminal_norm": 0.0,
                "shaping_norm": norm,
                "applied_l2": norm * entry.STEP,
                "updated_parameters": list(entry.PARAMETERS[2:]) if changed else [],
            },
        )
        audit = {
            "games": 1024,
            "terminal": 1024,
            "capped": 0,
            "runtime": {"backend": {"offline_only": True, "abi": "x86_64", "service": "fl16-local-batch"}},
            "checkpoint_sha": entry.digest(candidate),
            "mobile_sha": entry.digest(mobile),
        }
        entry.write(out / "wall-clock.json", {"completed": True, "seconds": 20, "audit": audit})

    monkeypatch.setattr(entry.subprocess, "run", collect)
    row = entry.run(run_dir)
    assert len(calls) == 1 and row["losses"] == 1024 and row["updated"] == changed
    assert entry.read(run_dir / "rounds.json") == [row]
    assert entry.run(run_dir, check=True)["completed"] == 1
    out = run_dir / "round-0001"
    report_path = out / "batch-1024/report.json"
    report = entry.read(report_path)
    parent = run_dir.parent / "parent.pt"
    teacher = entry.local_catalog().select("firstlight_hog26_legacy")
    game = out / "reward-games/0000.json"
    first = entry.read(game)
    entry.write(game, dict(first, initial_tick=130), compact=True)
    with pytest.raises(ValueError, match="零拍"):
        entry.result(out, 1, report["seed"], parent, teacher)
    entry.write(game, first, compact=True)
    assert entry.read(game) == first and game.read_text().count("\n") == 1
    if changed:
        entry.write(report_path, dict(report, baseline={**report["baseline"], "state_mse": 0.25}))
    else:
        entry.write(report_path, dict(report, trained_decisions=report["decisions"] + 1))
    with pytest.raises(ValueError, match="训练摘要"):
        entry.result(out, 1, report["seed"], parent, teacher)


@pytest.mark.parametrize("expanded", [False, True])
def test_worker_checks_round_before_collection(run_dir, monkeypatch, expanded):
    import sys

    from fl_royale import reward_worker

    info = entry.run(run_dir, check=True)
    out = run_dir / "round-0001"
    parent = run_dir.parent / "parent.pt"
    argv = ["fl_royale.reward_worker", "--out", str(out), "--seed", "123", "--parent", str(parent)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(reward_worker, "local_catalog", entry.local_catalog)
    calls = []
    monkeypatch.setattr(reward_worker, "train", lambda *args, expanded: calls.append((*args, expanded)))
    pause = run_dir / "PAUSE"
    pause.touch()
    with pytest.raises(InterruptedError):
        reward_worker.main()
    pause.unlink()
    receipt = out.with_suffix(".interface.json")
    info = dict(entry.training_inputs(info["parent"], info["teacher"], expanded=expanded), sources=info["sources"], seed=123)
    entry.write(receipt, info)
    reward_worker.main()
    for altered in (
        {"teacher": "0" * 64},
        {"seed": 124},
        {"transport": "tcp"},
        {"teacher_transport": "pickle"},
        {"student_transport": "dense_v1"},
        {"recipe": "obsolete"},
        {"port": 4567},
    ):
        entry.write(receipt, dict(info, **altered))
        with pytest.raises(RuntimeError, match="启动记录"):
            reward_worker.main()
    assert len(calls) == 1
    assert calls[0][:3] == (out, 123, parent)
    assert calls[0][-1] is expanded


def test_reward_worker_requires_parent_before_opening_worlds(run_dir, monkeypatch):
    import sys

    from fl_royale import reward_worker

    out = run_dir / "unexpected"
    monkeypatch.setattr(sys, "argv", ["fl_royale.reward_worker", "--out", str(out), "--seed", "123"])
    monkeypatch.setattr(reward_worker, "local_catalog", lambda: pytest.fail("缺少父权重不应加载模型"))
    with pytest.raises(SystemExit) as exc:
        reward_worker.main()
    assert exc.value.code == 2 and not out.exists()


def test_reward_plan_only_allows_full_batch_with_unique_seeds():
    plan = entry.training_plan(123)
    assert len(plan) == len({seed for seed, _ in plan}) == 1024
    assert sum(owner for _, owner in plan) == 512
    with pytest.raises(ValueError, match="独立种子"):
        entry.verify([], plan[:256])
    plan[1] = (plan[0][0], 1)
    with pytest.raises(ValueError, match="独立种子"):
        entry.verify([], plan)


def test_holdout_seed_excludes_historical_batches_wider_than_1024(tmp_path, monkeypatch):
    base = 1_000_000_000
    entry.write(tmp_path / "inputs.json", {"seed": base, "worlds": 10_000})
    choices = iter((7919 * 1025, 700_000_000))
    monkeypatch.setattr("fl_royale.train_rewards.secrets.randbelow", lambda _: next(choices))
    assert entry.new_seed(tmp_path) == base + 700_000_000


def test_history_parity_samples_both_perspectives_in_every_worker():
    from fl_royale.reward_worker import batch, check_history_world

    plan = entry.training_plan(987)
    span = batch.REWARD_TRAINING.span
    for start in range(0, len(plan), span):
        assert [plan[i][1] for i in range(start, start + span) if check_history_world(i)] == [0, 1]


def test_expansion_is_opt_in_and_respects_stop(run_dir):
    (run_dir / "STOP-TRAINING").touch()
    old = entry.run(run_dir, check=True)
    new = entry.run(run_dir, check=True, expand_policy=True)
    assert old["recipe"] == entry.RECIPE and new["recipe"] == entry.EXPANDED_RECIPE
    assert old["parent"] == new["parent"] and old["stopped"] == new["stopped"] == ["STOP-TRAINING"]
    with pytest.raises(InterruptedError):
        entry.run(run_dir, expand_policy=True)
    assert not (run_dir / "round-0001.interface.json").exists()
