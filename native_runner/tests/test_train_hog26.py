import pytest

from native_runner.training.v4.cache import write_il_cache_index
from tools.train_hog26 import prepare_splits, select_checkpoint


def test_selection_requires_matching_epoch_end_checkpoint():
    rows = []
    for epoch, score in enumerate([0.58, 0.54, 0.57]):
        step = (epoch + 1) * 10
        rows.extend([
            dict(event="validation", epoch=epoch, update_step=step, decision_nll=score,
                 act_decision_nll=10, gate_act_frames=10, gate_wait_frames=100),
            dict(event="checkpoint", update_step=step, next_group=0, next_epoch=epoch + 1),
        ])
    best, checkpoint = select_checkpoint(rows, 3)
    assert best["epoch"] == 1 and checkpoint["update_step"] == 20
    with pytest.raises(ValueError):
        select_checkpoint(rows[:-1], 3)
    rows[2]["decision_nll"] = float("nan")
    with pytest.raises(ValueError):
        select_checkpoint(rows, 3)


def test_reject_holdout_and_historical_overlap(tmp_path):
    cache, holdout = tmp_path / "train", tmp_path / "holdout"
    for directory in (cache, holdout):
        directory.mkdir()
        write_il_cache_index(directory / "index.json", [], contract={
            "action_receipt": "single-deploy-elixir-debit-v1",
            "expert_timing": "baked-issue-v1", "lanes": "hog-owner-only",
        })
    tags = cache / "train_tags.txt"
    tags.write_text("a\n")
    (holdout / "validation_tags.txt").write_text("b\n")
    (holdout / "test_tags.txt").write_text("c\n")
    assert prepare_splits([cache], holdout, []) == ({"a"}, {"b"}, {"c"})
    with pytest.raises(ValueError):
        prepare_splits([cache], holdout, [tags])
    for duplicate in ("b", "c"):
        tags.write_text(duplicate)
        with pytest.raises(ValueError):
            prepare_splits([cache], holdout, [])


def test_resume_only_on_complete_matching_checkpoint(tmp_path):
    import json
    from tools.train_hog26 import resume_command

    command = ["train", "--seed", "71"]
    (tmp_path / "command.json").write_text(json.dumps(command))
    (tmp_path / "train_tags.txt").write_text("a\n")
    path = tmp_path / "checkpoint-step-00000012.pt"
    log = tmp_path / "train-metrics.jsonl"
    log.write_text(json.dumps(dict(event="checkpoint", update_step=12, path=str(path))) + "\n")
    with pytest.raises(ValueError):
        resume_command(tmp_path, command, {"a"})
    path.touch()
    assert resume_command(tmp_path, command, {"a"}) == command + ["--resume", str(path)]
    for args, tags in ((command + ["--other"], {"a"}), (command, {"b"})):
        with pytest.raises(ValueError):
            resume_command(tmp_path, args, tags)
    log.write_text(log.read_text() + '{"event":"train"}\n')
    with pytest.raises(ValueError):
        resume_command(tmp_path, command, {"a"})


def test_lane_training_and_evaluation_share_architecture_but_not_training_flags(tmp_path, monkeypatch):
    import json
    import sys
    from tools import train_hog26 as cli

    out = tmp_path / "run"
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1:
            rows = [
                dict(event="validation", epoch=0, update_step=1, decision_nll=0.5,
                     act_decision_nll=9, gate_act_frames=1, gate_wait_frames=2),
                dict(event="checkpoint", next_epoch=1, next_group=0, update_step=1, path=str(out / "one.pt")),
            ]
            (out / "train-metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (out / "one.pt").touch()

    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli, "prepare_splits", lambda *_: ({"a"}, {"b"}, {"c"}))
    monkeypatch.setattr(cli, "verify_checkpoint", lambda *_: None)
    args = [
        "train_hog26", "--cache", "cache", "--holdout", "holdout", "--out", str(out),
        "--epochs", "1", "--learning-rate", "0.0003", "--lane-encoder", "--stage-shard",
        "--prefetch-depth", "2", "--delay-neighbor-weight", "0.05", "--fast-il", "--resident-gib", "8",
        "--max-time-steps", "480", "--balance-chunks", "--anticipation-weight", "0.45",
    ]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    train, test = commands
    for cmd in (train, test):
        assert "--lane-encoder" in cmd and "--light-encoder" not in cmd
        assert cmd[cmd.index("--prefetch-depth") + 1] == "2"
    assert "--stage-shard" in train and "--stage-shard" not in test
    assert "--balance-chunks" in train and "--balance-chunks" not in test
    assert train[train.index("--resident-gib") + 1] == "8.0" and "--resident-gib" not in test
    assert train[train.index("--delay-neighbor-weight") + 1] == "0.05"
    assert train[train.index("--anticipation-weight") + 1] == "0.45"
    assert "--anticipation-weight" not in test
    assert "--delay-neighbor-weight" not in test
    assert test[test.index("--evaluate-checkpoint") + 1] == str(out / "one.pt")
    assert (out / "best.pt").resolve() == out / "one.pt"


@pytest.mark.parametrize("options", [
    ["--stage-shard", "--prefetch-chunks"], ["--stage-shard", "--shards-per-rank", "2"],
    ["--lane-encoder", "--light-encoder"], ["--prefetch-depth", "0"], ["--delay-neighbor-weight", "0.4"],
    ["--balance-chunks"], ["--resident-gib", "10"], ["--stage-shard", "--resident-gib", "nan"],
    ["--stage-shard", "--resident-gib", "-1"], ["--anticipation-weight", "1"],
    ["--fast-il", "--lane-encoder", "--anticipation-weight", "-1"],
    ["--fast-il", "--lane-encoder", "--anticipation-weight", "inf"],
])
def test_invalid_training_options_fail_before_creating_output(tmp_path, monkeypatch, options):
    import sys
    from tools import train_hog26 as cli

    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "train_hog26", "--cache", "cache", "--holdout", "holdout", "--out", str(out),
        "--learning-rate", "0.0003", *options,
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not out.exists()


def test_cleanup_requires_complete_matching_test_and_only_removes_logged_models(tmp_path, monkeypatch):
    import json
    from tools import recover_hog26 as recovery
    from tools.train_hog26 import _keep_selected
    from native_runner.training.v4.policy_session import sha256_file

    index, validation, train = (tmp_path / name for name in ("index.json", "validation.txt", "train_tags.txt"))
    for path in (index, validation, train):
        path.write_text(path.name)
    command = ["--index", str(index), "--validation-tags", str(validation)]

    def load(path, *, stage, step):
        assert stage == "imitation"
        return dict(checkpoint_id=path.read_text(), extra=dict(
            next_epoch=step, next_group=0, cache_indexes=[str(index)],
            cache_index_sha256={str(index): sha256_file(index)}, train_tags_sha256=sha256_file(train),
            validation_tags_sha256=sha256_file(validation),
        ))

    monkeypatch.setattr(recovery, "read_training_checkpoint", load)
    paths = [tmp_path / f"checkpoint-step-{step:08d}.pt" for step in (1, 2, 3, 4)]
    rows = []
    for i, path in enumerate(paths, start=1):
        path.write_text(str(i))
        if i < 4:
            rows.append(dict(event="checkpoint", path=str(path), update_step=i, checkpoint_id=str(i),
                             next_epoch=i, next_group=0))
    selected = rows[1]
    (tmp_path / "best.pt").symlink_to(paths[1].name)
    (tmp_path / "test").mkdir()
    log = tmp_path / "test/train-metrics.jsonl"
    result = dict(event="validation", update_step=1, gate_act_frames=10, gate_wait_frames=150,
                  decision_nll=0.4, act_decision_nll=8.0)
    log.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="测试结果"):
        _keep_selected(tmp_path, rows, selected, command)
    log.write_text(json.dumps(dict(result, update_step=2)))
    paths[2].write_text("其他任务")
    with pytest.raises(ValueError, match="检查点标识"):
        _keep_selected(tmp_path, rows, selected, command)
    assert all(p.is_file() for p in paths)
    paths[2].write_text("3")
    _keep_selected(tmp_path, rows, selected, command)
    assert [p.is_file() for p in paths] == [False, True, False, True]
    assert (tmp_path / "best.pt").read_text() == "2"
