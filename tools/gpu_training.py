"""只读查看 NVIDIA 显卡和当前训练进程，无需加载 PyTorch。"""

import csv
import gzip
import zlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def query(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return csv.reader(output.splitlines(), skipinitialspace=True)


def training_dir(pid):
    try:
        proc = Path("/proc") / pid
        args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        directory = _output_arg(args)
        if directory is not None:
            return (proc / "cwd").resolve() / directory
    except (OSError, IndexError, ValueError):
        pass
    return None


def _output_arg(args):
    for module, flag in (("native_runner.training.v4.train_imitation_cache", "--output-dir"),
                         ("native_runner.training.v4.train_live_offline_rl", "--out"),
                         ("tools.train_ppo_fl16", "--out"),
                         ("native_runner.training.replay252k.train", "--out"),
                         ("native_runner.crx_engine.re.ppo_selfplay", "--out")):
        if module in args or module.replace(".", "/") + ".py" in args or any(
                arg.endswith("/" + module.replace(".", "/") + ".py") for arg in args):
            for i, arg in enumerate(args):
                if arg == flag and i + 1 < len(args):
                    return args[i+1]
                if arg.startswith(flag + "="):
                    return arg.split("=", 1)[1]
    return None


def _ppo_report(path):
    start = last = rollout = None
    count = failed = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            event = row["event"]
            if event == "start":
                start, last, rollout = row, None, None
                count = failed = 0
            elif event == "match_done":
                count = row["match"]
            elif event == "match_error":
                failed += 1
            elif event == "rollout":
                rollout = row
            elif event == "update_done":
                last = row
                count = failed = 0
    if start is None:
        print("  PPO 等待启动记录")
        return
    step = last["update"] if last else start.get("update", 0)
    print(f"  PPO 已完成 {step} 轮  当前采集 {count}/{start['matches_per_update']} 局  失败 {failed} 局")
    if rollout:
        print(f"  最近批次 {rollout['valid_frames']:,} 帧  采集用时 {rollout['collect_s']:.1f} 秒")
    if last and "ppo_approx_kl" in last:
        print(f"  最近更新末批 KL {last['ppo_approx_kl']:.5f}")


def _replay_report(directory, pending):
    record = json.loads(pending.read_text(encoding="utf-8"))
    counts = record["counts"]
    identity = record["identity"]
    target = identity.get("arena_games", identity["target"])
    print(f"  {directory}  盘余 {shutil.disk_usage(directory).free / 2**30:.2f} GiB")
    print(f"  全卡组 {counts.get('general_games', 0):,} 局  速猪专精 {counts['games']:,} 局次")
    if "auxiliary_games" in counts:
        print(f"  辅助任务补充 {counts['auxiliary_games']:,} 局次")
    if (directory / "PAUSE").exists():
        print("  已请求在完整更新后暂停")
    for prefix, label in (("ppo", "PPO"), ("duel", "交叉博弈")):
        path = directory / f"{prefix}-1.jsonl.gz"
        if not path.is_file():
            continue
        # 只统计可读的完整行。追加中的压缩成员可能尚未写入尾部校验码。
        count = 0
        try:
            with gzip.open(path, "rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        count += 1
        except EOFError:
            pass
        except zlib.error as error:
            raise ValueError("压缩日志损坏") from error
        print(f"  {label} 已写入 {count:,}/{target:,} 局，已提交进度以断点复核为准")


def report(directory):
    pending = directory / "pending-arena.json"
    if pending.is_file():
        return _replay_report(directory, pending)

    rl_path = directory / "rl-progress.json"
    if rl_path.is_file():
        row = json.loads(rl_path.read_text(encoding="utf-8"))
        candidate = f"  候选 {row['candidate']}/{row['total']}" if "candidate" in row else ""
        print(f"  {directory}  日志距今 {max(0, time.time() - rl_path.stat().st_mtime):.0f} 秒"
              f"  盘余 {shutil.disk_usage(directory).free / 2**30:.2f} GiB")
        print(f"  离线强化学习  {row['stage']}{candidate}  {row.get('matches', 0)} 局"
              f"  {row.get('frames', 0):,} 帧  已用 {row['elapsed_s']:.1f} 秒")
        return
    path = directory / "train-metrics.jsonl"
    ppo_path = directory / "ppo_metrics.jsonl"
    if ppo_path.is_file():
        age = max(0, time.time() - ppo_path.stat().st_mtime)
        print(f"  {directory}  日志距今 {age:.0f} 秒  盘余 {shutil.disk_usage(directory).free / 2**30:.2f} GiB")
        return _ppo_report(ppo_path)
    if not path.exists():
        print(f"  {directory}  等待训练或评估指标")
        return
    latest = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["event"] == "startup":
                latest.clear()
            latest[row["event"]] = row
    age = max(0, time.time() - path.stat().st_mtime)
    print(f"  {directory}  日志距今 {age:.0f} 秒  盘余 {shutil.disk_usage(directory).free / 2**30:.2f} GiB")
    if start := latest.get("startup"):
        print(f"  {start['selected_replays']:,} 局  {start['selected_owner_sequences']:,} 条轨迹"
              f"  每轮 {start['selected_owner_frames']:,} 帧")
    if row := latest.get("train"):
        print(f"  第 {row['epoch'] + 1} 轮  第 {row['update_step']:,} 步  总进度 {row['progress']:.2%}"
              f"  平均 {row['owner_frames_s']:,.0f} 帧/秒  预计剩余 {row['eta_s'] / 60:.1f} 分钟")
    if result := latest.get("validation"):
        print(f"  验证步数 {result['update_step']}  决策负对数似然 {result['decision_nll']:.6f}")
    if group := latest.get("group_complete"):
        print(f"  最近完成组 {group['owner_frames_s']:,.0f} 帧/秒"
              f"  缓存等待 {group['cache_wait_s_rank0']:.3f} 秒"
              f"  显存峰值 {group['cuda_peak_allocated_bytes'] / 2**30:.2f} GiB")


def main():
    fields = "uuid,index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    devices = {}
    for uuid, index, name, busy, used, total, temp, watts in query("gpu", fields):
        devices[uuid] = index
        print(f"GPU {index}  {name}  利用率 {busy}%  显存 {used}/{total} MiB  {temp}°C  {watts} W")
    found = False
    for uuid, pid, mib in query("compute-apps", "gpu_uuid,pid,used_memory"):
        if directory := training_dir(pid):
            found = True
            print(f"GPU {devices.get(uuid, '?')}  训练进程 {pid}  显存 {mib} MiB")
            try:
                report(directory)
            except (OSError, KeyError, ValueError) as error:
                print(f"  暂时无法解析训练日志 {error}")
    if not found:
        print("未识别到使用 GPU 的训练进程")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"无法查询显卡 {error}") from error
