"""用手机安装包中的速猪模型做独立原生内战评估。"""

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import torch

from fl_royale.models import digest
from fl_royale.phone_timing import validate as validate_phone_timing
from fl_royale.reward_worker import collect
from fl_royale.tools.engine_profiles import V16
from fl_royale.tools.verify_reward_policy import compare_teacher, read_build
from fl_royale.train_rewards import REPO, new_seed, read, sources, write


ANDROID_COMPONENTS = (
    "/apex/com.android.runtime/bin/linker64",
    "/apex/com.android.runtime/lib64/bionic/libc.so",
    "/apex/com.android.runtime/lib64/bionic/libm.so",
    "/apex/com.android.runtime/lib64/bionic/libdl.so",
    "/apex/com.android.art/lib64/libart.so",
    "/apex/com.android.art/javalib/core-oj.jar",
    "/system/framework/framework.jar",
)


def phone_fingerprint(serial):
    def shell(*args):
        return subprocess.check_output(["adb", "-s", serial, "shell", *args], text=True, timeout=45).strip()

    paths = shell("pm", "path", "com.firstlight.offline").splitlines()
    if len(paths) != 1 or not re.fullmatch(r"package:/data/app/[a-zA-Z0-9/._=~-]+/base\.apk", paths[0]):
        raise ValueError("手机未装单包版 FL Royale")
    apk = shell("sha256sum", paths[0].removeprefix("package:")).split()[0]
    system = {
        key: shell("getprop", key)
        for key in ("ro.build.fingerprint", "ro.product.cpu.abi", "ro.build.version.security_patch")
    }
    if not re.fullmatch("[0-9a-f]{64}", apk) or system["ro.product.cpu.abi"] != "arm64-v8a" or not all(system.values()):
        raise ValueError("缺少手机安装包或运行组件指纹")
    components = {
        path: sha for sha, path in (line.split() for line in shell("sha256sum", *ANDROID_COMPONENTS).splitlines())
    }
    if components.keys() != set(ANDROID_COMPONENTS) or any(
        not re.fullmatch("[0-9a-f]{64}", sha) for sha in components.values()
    ):
        raise ValueError("缺少 Android 原生运行组件摘要")
    return {"apk_sha256": apk, "android": system, "android_sha256": components}


def evaluate(build, directory, checkpoint, serial):
    directory = directory.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    started = time.monotonic()
    with (directory.parent / "continued/run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, teacher, student, mobile, onnx = read_build(build)
        expected = student["replay_checkpoint_sha256"]
        rounds = read(directory / "rounds.json")
        if digest(checkpoint) != expected or not any(
            checkpoint == Path(row["candidate"]).resolve() for row in rounds
        ):
            raise ValueError("评估权重与手机模型或本仓候选归档不符")

        phone = phone_fingerprint(serial)
        if (
            manifest["apk_sha256"] != phone["apk_sha256"]
            or manifest["ruleset_id"] != V16.ruleset_id
            or manifest["content_version"] != V16.content_version
        ):
            raise ValueError("安装包、底包版本或对战规则与手机不一致")
        calibration = directory / "phone-timing.json"
        phone_timing = read(calibration) if calibration.exists() else None
        validate_phone_timing(phone_timing)
        if phone_timing is not None and phone_timing["apk_sha256"] != phone["apk_sha256"]:
            raise ValueError("手机命令标定对应另一份安装包，请重新采集")
        with ZipFile(build / "fl-royale.apk") as archive:
            fingerprints = {
                name: hashlib.sha256(archive.read(name)).hexdigest()
                for name in ("lib/arm64-v8a/libg.so", "assets/fingerprint.json", "assets/assets.scdb")
            }
        if tuple(fingerprints.values()) != (V16.libg_sha256, V16.fingerprint_sha256, V16.scdb_sha256):
            raise ValueError("手机包的引擎、资源指纹或卡表不符")
        phone_at_start = dict(phone)
        phone.update(files=fingerprints, mobile_sha256=student["sha256"], teacher_onnx_sha256=hashlib.sha256(onnx).hexdigest())
        teacher.verify()
        torch.set_num_threads(1)
        decoder = compare_teacher(onnx, teacher)
        source = dict(sources(), **{"fl_royale/tools/evaluate_reward_policy.py": digest(Path(__file__))})
        seed = new_seed(directory.parent)
        folder = directory / "phone-evaluations"
        folder.mkdir(exist_ok=True)
        out = folder / str(seed)
        print(f"已确认手机安装包与候选权重，独立评估目录 {out}", flush=True)
        report, runtime, _, _ = collect(
            out, seed, checkpoint, teacher, grad=None, installed=(phone, mobile), phone_timing=phone_timing,
        )
        if (
            any(digest(REPO / name) != sha for name, sha in source.items())
            or phone_fingerprint(serial) != phone_at_start
        ):
            raise ValueError("评估期间手机环境或采集源码发生变化")
        if runtime["backend"]["content_sha256"] != fingerprints["assets/assets.scdb"]:
            raise ValueError("训练引擎卡表与手机不一致")
        report.update(
            output=str(out), runtime=runtime, teacher_decoder=decoder,
            seconds=time.monotonic() - started, sources=source,
        )
        write(out / "evaluation.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("build", type=Path, help="含 APK 和构建清单的目录")
    parser.add_argument("directory", type=Path, help="已有的师生训练目录")
    parser.add_argument("checkpoint", type=Path, help="与已安装 APK 对应的候选权重")
    parser.add_argument("--phone", required=True, help="实体手机的 ADB 设备序列号")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.build, args.directory, args.checkpoint, args.phone), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
