"""从中断的速猪训练中提取可续训的完整前缀，保留原目录。"""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from native_runner.training.v4.policy_session import sha256_file
from native_runner.training.v4.run_files import read_training_checkpoint, training_lock


def _completed_prefix(log):
    rows = []
    end = 0
    with log.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break  # 中断时最后一行可能只写入了部分字节
            row = json.loads(line)
            rows.append(row)
            if row["event"] == "checkpoint":
                end = len(rows)
    if not end:
        raise ValueError("没有完整的检查点记录")
    return rows[:end]


def verify_checkpoint(source, row, command):
    step = row["update_step"]
    name = f"checkpoint-step-{step:08d}.pt"
    path = source / name
    if path.is_symlink() or row["path"] != str(path):
        raise ValueError("检查点路径与训练目录不一致")
    payload = read_training_checkpoint(path, stage="imitation", step=step)
    extra = payload["extra"]
    if (payload["checkpoint_id"] != row["checkpoint_id"]
            or any(extra.get(key) != row[key] for key in ("next_epoch", "next_group"))):
        raise ValueError("检查点标识或训练进度与日志不一致")
    expected_timing = float(command[command.index("--timing-weight") + 1]) if "--timing-weight" in command else 1.0
    if extra.get("timing_weight", 1.0) != expected_timing:
        raise ValueError("检查点时机权重与原训练命令不一致")
    indexes = [str(Path(command[i+1]).resolve()) for i, key in enumerate(command) if key == "--index"]
    validation = Path(command[command.index("--validation-tags") + 1])
    if (not indexes or indexes != extra["cache_indexes"]
            or {p: sha256_file(Path(p)) for p in indexes} != extra["cache_index_sha256"]
            or sha256_file(source / "train_tags.txt") != extra["train_tags_sha256"]
            or sha256_file(validation) != extra["validation_tags_sha256"]):
        raise ValueError("缓存索引或训练、验证划分已经变化")
    return path


def recover(source: Path, out: Path):
    source, out = source.resolve(), out.resolve()
    if out.exists() or source in out.parents:
        raise ValueError("请使用原目录之外的新输出目录")
    with training_lock(source):
        if any((source / name).exists() for name in ("selection.json", "best.pt", "test")):
            raise ValueError("已进入选优或测试阶段，禁止重复测试")
        command = json.loads((source / "command.json").read_text())
        for option, old, new in (("--output-dir", source, out),
                                 ("--train-tags", source / "train_tags.txt", out / "train_tags.txt")):
            index = command.index(option) + 1
            if command.count(option) != 1 or command[index] != str(old):
                raise ValueError("训练命令与原目录不匹配")
            command[index] = str(new)
        rows = _completed_prefix(source / "train-metrics.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".recover-") as tmp:
            stage = Path(tmp)
            shutil.copyfile(source / "train_tags.txt", stage / "train_tags.txt")
            previous = -1
            for row in rows:
                if row["event"] != "checkpoint":
                    continue
                if row["update_step"] <= previous:
                    raise ValueError("检查点步数未严格递增")
                previous = row["update_step"]
                path = verify_checkpoint(source, row, command)
                shutil.copyfile(path, stage / path.name)
                if sha256_file(path) != sha256_file(stage / path.name):
                    raise ValueError("检查点复制校验失败")
                row["path"] = str(out / path.name)
            report = {"source": str(source), "update_step": previous, "rows": len(rows),
                      "checkpoint_id": rows[-1]["checkpoint_id"]}
            for name, data in (("command.json", command), ("recovery.json", report)):
                (stage / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            with (stage / "train-metrics.jsonl").open("w", encoding="utf-8") as log:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=log)
            stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recover(args.from_run, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
