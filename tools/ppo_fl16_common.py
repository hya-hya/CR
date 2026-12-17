"""独立离线 PPO 训练包的构建回执、设备会话和本仓模型选择。"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import socket
import subprocess
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from fl_royale.tools.engine_profiles import V16
from native_runner.training.v4.offline_backend_fl16 import PACKAGE, RUNTIME_FINGERPRINT, SOCKET_NAME

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APK = ROOT / "fl_royale/dist/fl-ppo.apk"
CATALOG = ROOT / "fl_royale/config/ai_catalog.json"
LAUNCHER = "com.firstlight.offline.ResourceBootstrapActivity"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_checkpoint(catalog: Path = CATALOG) -> Path:
    config = json.loads(catalog.read_text(encoding="utf-8"))
    entries = [entry for entry in config["models"] if entry["id"] == config["default"]]
    if len(entries) != 1:
        raise ValueError("自训模型目录没有唯一的默认 V4 策略")
    entry = entries[0]
    checkpoint = (catalog.parent / entry["checkpoint"]).resolve(strict=True)
    if digest(checkpoint) != entry["sha256"]:
        raise ValueError("自训 V4 权重与本仓模型目录摘要不符")
    return checkpoint


def check_apk(apk: Path) -> dict:
    receipt = json.loads(apk.with_suffix(".build.json").read_text(encoding="utf-8"))
    expected = {
        "release": "2.0-ppo", "apk": apk.name, "package": PACKAGE, "launcher": LAUNCHER,
        "content_version": V16.content_version, "base_apk_sha256": V16.pristine_sha256,
        "engine_libg_sha256": V16.libg_sha256, "engine_build_id": V16.build_id,
        "content_sha256": V16.scdb_sha256, "ruleset_id": V16.ruleset_id,
        "source_fingerprint_sha256": V16.fingerprint_sha256, "runtime_fingerprint_sha256": RUNTIME_FINGERPRINT,
        "apk_bytes": apk.stat().st_size, "apk_sha256": digest(apk),
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"离线训练包构建回执不符，字段为 {key}")
    with zipfile.ZipFile(apk) as archive:
        names = archive.namelist()
        for library, key in (("libg.so", "engine_libg_sha256"), ("libcrprobe.so", "probe_sha256")):
            name = "lib/arm64-v8a/" + library
            if names.count(name) != 1:
                raise ValueError(f"训练包必须包含且仅包含一份 {name}")
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != receipt.get(key):
                    raise ValueError(f"离线训练包内 {library} 的指纹不匹配")
    return receipt


def add_device_options(parser: argparse.ArgumentParser):
    parser.add_argument("--serial", help="已连接的 ADB 序列号，单设备时自动选择")
    parser.add_argument("--apk", type=Path, default=DEFAULT_APK, help="独立训练包，旁边须有同名 .build.json")
    parser.add_argument("--build", action="store_true", help="用本地底包离线重建、核验并安装训练包")
    parser.add_argument("--install", action="store_true", help="安装已核验的独立训练包")
    parser.add_argument("--startup-timeout", type=int, default=120, help="等待本地训练服务就绪的秒数")


def _adb(serial: str | None, *args: str, timeout=60, check=True):
    command = ["adb", *(["-s", serial] if serial else []), *args]
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
    if check and result.returncode:
        raise RuntimeError(f"ADB {args[0]} 失败，{result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def _select_serial(requested):
    lines = _adb(None, "devices").splitlines()
    devices = [parts[0] for line in lines if len(parts := line.split()) >= 2 and parts[1] == "device"]
    if requested is not None:
        if requested not in devices:
            raise RuntimeError("指定的 ADB 设备未连接或未授权")
        return requested
    if len(devices) != 1:
        raise RuntimeError("需要唯一的已授权 ADB 设备，多设备请指定 --serial")
    return devices[0]


def _check_installed(serial, proof):
    path = _adb(serial, "shell", "pm", "path", PACKAGE, check=False).removeprefix("package:")
    if not re.fullmatch(r"/data/app/[a-zA-Z0-9=_~+./-]+/base\.apk", path):
        raise RuntimeError("设备没有独立训练包，首次运行请加 --install 或 --build")
    checksum = _adb(serial, "shell", "sha256sum", path).split()
    if not checksum or checksum[0] != proof["apk_sha256"]:
        raise RuntimeError("设备训练包与本地签名成品不同，请用 --install 安装本次构建")


def _wait_ready(port, timeout):
    # 首次解包期间 ADB 已经接受连接，设备服务可能尚未监听。只重试无副作用的就绪查询。
    end = time.monotonic() + timeout
    problem = "尚未完成资源初始化"
    while time.monotonic() < end:
        try:
            with (
                socket.create_connection(("127.0.0.1", port), timeout=min(3, timeout)) as conn,
                conn.makefile("rb") as reader,
            ):
                while (remaining := end - time.monotonic()) > 0:
                    # 原生派发最多等待 30 秒。未收到答复时不能向单会话服务重复排队。
                    conn.settimeout(remaining)
                    conn.sendall(b"ready\n")
                    line = reader.readline(1024)
                    if not line:
                        raise ConnectionError("训练包未监听")
                    reply = json.loads(line)
                    if reply.get("ok") is not True:
                        raise RuntimeError(f"训练包拒绝就绪请求，{reply}")
                    if reply.get("ready") is True:
                        # 游戏线程就绪后仍可能落盘热更清单。正式会话只在摘要能稳定读完后启动。
                        conn.sendall(b"describe\n")
                        proof = json.loads(reader.readline(4096))
                        if proof.get("ok") is True:
                            return
                        if proof.get("error") != "无法读取引擎、桥或资源文件":
                            raise RuntimeError(f"训练包拒绝启动核验，{proof}")
                        problem = proof["error"]
                        break
                    problem = "尚未完成资源初始化"
                    time.sleep(0.4)
        except TimeoutError as error:
            raise TimeoutError("离线训练服务未响应就绪查询，已停止重连") from error
        except OSError as error:
            problem = str(error)
        time.sleep(0.4)
    raise TimeoutError(f"离线训练服务在 {timeout} 秒内未就绪，{problem}")


@contextmanager
def training_device(args, records: Path):
    """只管理本次打开的端口和训练进程，保留调用方原有服务及其他转发。"""
    serial = _select_serial(args.serial)
    apk = args.apk.expanduser().resolve()
    directory = ROOT / "fl_royale/build"
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / "ppo-device.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("当前仓库已有独立训练或评估会话在运行") from error
        if args.build:
            subprocess.run([
                str(ROOT / "fl_royale/.venv/bin/python"), str(ROOT / "fl_royale/tools/build.py"),
                "--offline", "--ppo", "--output", str(apk), "--rebuild",
            ], cwd=ROOT, check=True)
        proof = check_apk(apk)
        if args.install or args.build:
            _adb(serial, "install", "-r", str(apk), timeout=240)
        _check_installed(serial, proof)
        preexisting = _adb(serial, "shell", "pidof", PACKAGE, check=False)
        port = int(_adb(serial, "forward", "tcp:0", f"localabstract:{SOCKET_NAME}"))
        settings = {"FL16_PPO_PORT": str(port), "FL16_PPO_HOST": "127.0.0.1",
                    "FL16_PPO_RECORDS": str(records.resolve()), "FL16_PPO_PROBE_SHA256": proof["probe_sha256"]}
        previous = {key: os.environ.get(key) for key in settings}
        try:
            # 重入资源安装器会覆盖引擎启动后写出的运行时指纹。热启动只唤回游戏任务。
            if preexisting:
                _adb(serial, "shell", "am", "start", "-W", "-f", "0x34000000",
                     "-n", f"{PACKAGE}/com.supercell.clashroyale.GameApp")
            else:
                _adb(serial, "shell", "am", "start", "-W", "-n", f"{PACKAGE}/{LAUNCHER}")
            _wait_ready(port, args.startup_timeout)
            os.environ.update(settings)
            yield proof
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            try:
                _adb(serial, "forward", "--remove", f"tcp:{port}")
            finally:
                if not preexisting:
                    _adb(serial, "shell", "am", "force-stop", PACKAGE)
