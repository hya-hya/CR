"""安装独立自检包，只认本次启动对应的进程与日志。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

from engine_profiles import V16
from package_runtime_update import sha256
from pull_device_inputs import resolve_adb


def parse_result(log: str, run_id: str, *, model: str, model_sha: str, arch: str,
                 with_engine: bool, split: bool) -> dict | None:
    """只核对本次运行的引擎加载与推理；没有任何对战验证语义。"""
    _, marker, current = log.rpartition(f"runtime_begin id={run_id}\n")
    if not marker:
        return None
    if f"runtime_failed id={run_id}" in current:
        raise RuntimeError("端上自检失败，请查看本次进程日志")
    if f"runtime_ok id={run_id} " not in current:
        return None
    backend = "binder" if split else "local"
    completed = re.search(
        rf"^runtime_ok id={run_id} ruleset={V16.ruleset_id} model={re.escape(model)} "
        rf"first=(installed|reused) second=reused abi={re.escape(arch)}$", current, re.M,
    )
    parity = re.search(r"^parity_ok steps=6 actions=(\d+) max_abs_diff=([\d.Ee+-]+)$", current, re.M)
    if (not completed or not parity or not math.isfinite(float(parity[2]))
            or f"model ready sha256={model_sha} " not in current or "python_started" not in current
            or f"ort_backend={backend}\n" not in current
            or with_engine != ("engine_loaded abi=aarch64\n" in current)):
        raise RuntimeError("端上回执与本次引擎、模型或架构不一致")
    return {"check_id": run_id, "ruleset_id": V16.ruleset_id, "first": completed[1], "second": "reused",
            "runtime_ok": True, "runtime_libg_loaded": with_engine, "gameplay_verified": False,
            "abi": arch, "backend": backend,
            "model": model, "model_sha256": model_sha, "steps": 6, "actions": int(parity[1]),
            "state_max_abs_diff": float(parity[2])}


def client_evidence(log: str, run_id: str) -> dict | None:
    """将客户端与自检进程分开，前台活动存活不足以证明游戏引擎已加载。"""
    if ("FATAL EXCEPTION" in log or "Fatal signal" in log or f"client_mapping_failed id={run_id}" in log):
        raise RuntimeError("客户端发生异常或无法读取进程的库映射")
    current = (log + "\n").rpartition(f"client_paused id={run_id}\n")[-1]
    observations = re.findall(rf"^client_resumed id={run_id} abi=aarch64 mapped=(true|false) elapsed_ms=(\d+)$",
                              current, re.M)
    if not observations:
        return None
    mapped, elapsed = observations[-1]
    if int(elapsed) < 30000:
        return None
    unsupported = "Loaded with status: UnsupportedDevice" in log
    result = {"client_resumed_ms": int(elapsed), "client_libg_mapped": mapped == "true",
              "client_startup_ok": mapped == "true" and not unsupported}
    if unsupported:
        result["loader_status"] = "UnsupportedDevice"
        result["error"] = "原始客户端返回 UnsupportedDevice，当前设备未通过底包启动检查"
    elif mapped != "true":
        result["error"] = "GameApp 已运行 30 秒，但客户端进程未映射 libg.so"
    return result


def check_client(command, package: str, run_id: str, dest: Path) -> dict:
    print("正在核验独立 GameApp 进程，观察 30 秒的前台生命周期和 libg.so 映射", flush=True)
    deadline = time.monotonic() + 120
    pid = None
    while time.monotonic() < deadline:
        observed = command("shell", "pidof", package + ":client", check=False)
        if pid and pid != observed:
            raise RuntimeError(f"客户端进程已退出或重启，见 {dest}")
        if observed.isdecimal():
            pid = observed
            log = command("logcat", "-d", "-v", "raw", "--pid=" + pid, "-s",
                          "FLGameStartup:I", "WildcatLoader:I", "AndroidRuntime:E", "libc:F")
            log = "\n".join(line for line in log.splitlines() if line.startswith((
                "client_", "Loaded with status:", "FATAL EXCEPTION", "Fatal signal", "Caused by:")))
            dest.write_text(log + "\n", encoding="utf-8")
            try:
                result = client_evidence(log, run_id)
            except RuntimeError as exc:
                raise RuntimeError(f"{exc}，见 {dest}") from exc
            if result is not None:
                if command("shell", "pidof", package + ":client", check=False) != pid:
                    raise RuntimeError("客户端进程已退出")
                return {"client_pid": int(pid), **result}
        time.sleep(1)
    raise RuntimeError(f"未取得客户端进程的连续前台和引擎映射回执，见 {dest}")


def launch(apk: Path, *, adb_bin: str | None, serial: str | None, with_engine: bool, model: str,
           start_client: bool = False) -> dict:
    if start_client and not with_engine:
        raise ValueError("启动原始客户端需要包含 ARM64 引擎的自检包")
    adb = resolve_adb(adb_bin, sdk_only=True)
    if Path(adb[-1]).name == "waydroid_adb.py":
        raise ValueError("自检需要 SDK adb 的进程日志支持，请用 --adb 指定 platform-tools/adb")
    serial = serial or os.environ.get("CR_ADB_SERIAL")
    if serial == "waydroid":
        serial = os.environ.get("CR_ADB_REAL_SERIAL")
    if serial:
        adb.extend(("-s", serial))

    def command(*args: str, timeout: int = 30, check: bool = True) -> str:
        result = subprocess.run([*adb, *args], text=True, encoding="utf-8", errors="replace",
                                capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(f"adb 执行 {args[0]} 失败，{result.stderr.strip() or result.stdout.strip()}")
        return result.stdout.strip()

    host = command("shell", "getprop", "ro.product.cpu.abi")
    supported = command("shell", "getprop", "ro.product.cpu.abilist64").split(",")
    if host not in {"x86_64", "arm64-v8a"} or (with_engine and "arm64-v8a" not in supported):
        raise ValueError(f"目标设备不支持所需架构，主 ABI 为 {host}，64 位支持 {supported}")
    split = with_engine and host == "x86_64"
    arch = "aarch64" if with_engine or host == "arm64-v8a" else "x86_64"
    package = "com.firstlight.enginecheck" if with_engine else "com.firstlight.runtimecheck"
    service = apk.with_name("fl-ort-x86_64.apk")
    files = [service, apk] if split else [apk]
    digests = {p.name: sha256(p) for p in files}
    metadata = json.loads((apk.parent.parent / "android_model_catalog.json").read_text(encoding="utf-8"))
    model_sha = next(row["sha256"] for row in metadata["models"] if row["id"] == model)
    for item in files:
        print(f"正在安装自检组件 {item.name}，设备 ABI 为 {host}", flush=True)
        result = command("install", "-r", str(item), timeout=900)
        if "Success" not in result.splitlines():
            raise RuntimeError(f"无法确认安装结果 {result}")
    run_id = secrets.token_hex(16)
    component = package + "/com.firstlight.localruntime.CompatActivity"
    start = command("shell", "am", "start", "-W", "-S", "-n", component, "--es", "check_id", run_id,
                    "--ez", "start_client", str(start_client).lower(), timeout=120)
    pid = command("shell", "pidof", package, check=False)
    if not pid.isdecimal() or "Status: ok" not in start:
        raise RuntimeError(f"自检入口未能正常启动 {start}")
    dest = apk.with_suffix(".log")
    deadline = time.monotonic() + 600
    print(f"正在核验本次进程 {pid} 的端上状态", flush=True)
    while time.monotonic() < deadline:
        log = command("logcat", "-d", "-v", "raw", "--pid=" + pid, "-s",
                      "FLRuntimeCheck:I", "FirstlightOrtPolicy:I", "AndroidRuntime:E", "libc:F")
        dest.write_text(log + "\n", encoding="utf-8")
        if command("shell", "pidof", package, check=False) != pid:
            raise RuntimeError(f"自检进程退出或重启，见 {dest}")
        result = parse_result(log, run_id, model=model, model_sha=model_sha, arch=arch,
                              with_engine=with_engine, split=split)
        if result:
            result.update(package=package, process_id=int(pid), device_abi=host, apks=digests,
                          engine_build_id=V16.build_id if with_engine else None, version=V16.apk_version)
            print(f"端上六步动作与 PyTorch 一致，循环状态最大绝对误差 {result['state_max_abs_diff']:.6g}。", flush=True)
            receipt = apk.with_suffix(".check.json")
            if start_client:
                try:
                    result.update(check_client(command, package, run_id, apk.with_suffix(".client.log")))
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.update(client_startup_ok=False, error=str(exc))
            receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if start_client:
                if not result["client_startup_ok"]:
                    raise RuntimeError(f"{result['error']}，自检与客户端分项记录见 {receipt}")
                print("原始 GameApp 已启动并在前台持续运行 30 秒，确认进程映射了 libg.so。")
            print(f"本次自检回执 {receipt}。未验证离线对战。")
            return result
        time.sleep(1)
    raise RuntimeError(f"等待本次运行的自检回执超时，见 {dest}")
