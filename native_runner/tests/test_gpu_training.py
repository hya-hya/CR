"""训练看板对正在写入和断点续训的日志进行只读处理。"""

import json

from tools import gpu_training


def test_live_report(tmp_path, capsys):
    start = dict(event="startup", selected_replays=3, selected_owner_sequences=4, selected_owner_frames=1234)
    train = dict(event="train", epoch=0, update_step=10, progress=0.25, owner_frames_s=123, eta_s=60)
    path = tmp_path / "train-metrics.jsonl"
    content = "".join(json.dumps(row) + "\n" for row in (start, train))
    path.write_text(content + '{"event":')
    gpu_training.report(tmp_path)
    output = capsys.readouterr().out
    assert "3 局" in output and "4 条轨迹" in output
    assert "25.00%" in output and "123 帧/秒" in output
    path.write_text(content + json.dumps(start) + "\n")
    gpu_training.report(tmp_path)
    assert "25.00%" not in capsys.readouterr().out


def test_no_trainer(monkeypatch, capsys):
    def query(kind, fields):
        return [("uuid", "0", "显卡", "17", "100", "200", "60", "30")] if kind == "gpu" else []

    monkeypatch.setattr(gpu_training, "query", query)
    gpu_training.main()
    output = capsys.readouterr().out
    assert "17%" in output and "未识别" in output


def test_offline_progress(tmp_path, capsys):
    row = {"stage": "出牌门选型", "candidate": 2, "total": 5, "frames": 3210, "matches": 32, "elapsed_s": 4.5}
    (tmp_path / "rl-progress.json").write_text(json.dumps(row))
    gpu_training.report(tmp_path)
    text = capsys.readouterr().out
    assert "出牌门选型" in text and "2/5" in text and "3,210 帧" in text


def test_ppo_progress_resets_session_and_skips_incomplete_write(tmp_path, capsys):
    assert gpu_training._output_arg(["python", "-m", "native_runner.crx_engine.re.ppo_selfplay",
                                     "--out=abc"]) == "abc"
    assert gpu_training._output_arg(["python", "/repo/native_runner/crx_engine/re/ppo_selfplay.py",
                                     "--out", "abc"]) == "abc"
    path = tmp_path / "ppo_metrics.jsonl"
    rows = [dict(event="start", matches_per_update=8), dict(event="match_done", match=7),
            dict(event="start", update=4, matches_per_update=4), dict(event="match_error"),
            dict(event="match_done", match=2)]
    path.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows)+b'{"event":"\xe5')
    gpu_training.report(tmp_path)
    text = capsys.readouterr().out
    assert "4 轮" in text and "2/4 局" in text and "失败 1 局" in text


def test_replay252k_reports_only_written_lines(tmp_path, capsys):
    import gzip

    assert gpu_training._output_arg(["python", "-m", "native_runner.training.replay252k.train", "--out", "data"]) == "data"
    (tmp_path / "pending-arena.json").write_text(json.dumps({
        "counts": {"general_games": 242197, "games": 242197}, "identity": {"target": 242197}
    }))
    (tmp_path / "ppo-1.jsonl.gz").write_bytes(gzip.compress(b"{}\n{}\n") + gzip.compress(b"{}")[:-6])
    gpu_training.report(tmp_path)
    text = capsys.readouterr().out
    assert "全卡组 242,197" in text and "PPO 已写入 2/242,197" in text
    (tmp_path / "pending-arena.json").write_text(json.dumps({
        "counts": {"general_games": 242197, "games": 4553, "auxiliary_games": 99804},
        "identity": {"target": 242197, "arena_games": 500, "hog26_games": 4553}
    }))
    gpu_training.report(tmp_path)
    text = capsys.readouterr().out
    assert "全卡组 242,197" in text and "PPO 已写入 2/500" in text
    assert "速猪专精 4,553" in text and "辅助任务补充 99,804" in text
