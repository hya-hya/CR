"""从设备拉取已校验的 ARM64 底包与配套资源，16.635.1 可离线从底包还原。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_config import load, resolve_tool
from engine_profiles import PROFILES, V15, V16
from package_runtime_update import FINGERPRINT, VERSION, runtime_inputs, verify_base, verify_resources

DEFAULT_PACKAGE = "nullsroyale.rel.free"


def resolve_adb(explicit: str | None = None, *, sdk_only: bool = False) -> list[str]:
    if explicit:
        return [explicit]
    env_adb = os.environ.get("CR_ADB")
    if env_adb and not (sdk_only and Path(env_adb).name == "waydroid_adb.py"):
        return [env_adb]
    config = load()
    sdk_adb = resolve_tool(config["android_sdk"] / "platform-tools", "adb", ".exe")
    if sdk_adb.is_file():
        return [str(sdk_adb)]
    if found := shutil.which("adb"):
        return [found]
    waydroid_adb = ROOT.parent / "tools/waydroid_adb.py"
    if not sdk_only and waydroid_adb.is_file():
        return [sys.executable, str(waydroid_adb)]
    raise FileNotFoundError("未找到 adb，请通过 --adb 指定或配置 ANDROID_HOME")


def adb_cmd(adb: list[str], serial: str | None, *args: str) -> list[str]:
    cmd = list(adb)
    if serial:
        cmd.extend(("-s", serial))
    cmd.extend(args)
    return cmd


def pull_apk(adb: list[str], serial: str | None, package: str, destination: Path) -> dict[str, object]:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"保留现有底包，请使用 --skip-apk 或指定新的 --apk-out 路径 {destination}")
    out = subprocess.check_output(
        adb_cmd(adb, serial, "shell", "pm", "path", package),
        text=True,
        timeout=30,
    ).strip()
    remote_paths = [
        line.removeprefix("package:").strip()
        for line in out.splitlines()
        if line.strip().startswith("package:")
    ]
    if not remote_paths:
        raise RuntimeError(f"设备上未安装 {package}（需要 15.535.13 或 16.635.1 ARM64 单包）")
    remote_apk = next((p for p in remote_paths if p.endswith("/base.apk")), remote_paths[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "base.apk"
        subprocess.run(adb_cmd(adb, serial, "pull", remote_apk, str(staged)), check=True, timeout=180)
        info = verify_base(staged)
        os.link(staged, destination)
    return {"path": str(destination), "remote": remote_apk, **info}


def pull_update(adb: list[str], serial: str | None, package: str, destination: Path) -> dict[str, object]:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"保留现有资源，请指定新的 --update-out 目录 {destination}")
    remote_candidates = (f"/data/user/0/{package}/update", f"/data/data/{package}/update")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "runtime-update"
        pulled = False
        # 优先尝试 adb root 后直接 pull
        subprocess.run(adb_cmd(adb, serial, "root"), capture_output=True, timeout=20)
        for remote in remote_candidates:
            probe = subprocess.run(
                adb_cmd(adb, serial, "shell", f"test -f {remote}/fingerprint.json"),
                capture_output=True,
                timeout=15,
            )
            if probe.returncode == 0:
                res = subprocess.run(
                    adb_cmd(adb, serial, "pull", remote, str(staged)),
                    capture_output=True,
                    timeout=300,
                )
                if res.returncode == 0 and (staged / "fingerprint.json").is_file():
                    pulled = True
                    break
                shutil.rmtree(staged, ignore_errors=True)
        # 若 adbd 非 root，回退尝试 su -c tar 流读取（只读设备目录）
        if not pulled:
            tar_path = Path(temp) / "update.tar"
            for remote in remote_candidates:
                with tar_path.open("wb") as out_stream:
                    proc = subprocess.run(
                        adb_cmd(adb, serial, "exec-out", f"su 0 sh -c 'cd {remote} && tar -cf - .'"),
                        stdout=out_stream,
                        stderr=subprocess.PIPE,
                        timeout=300,
                    )
                if proc.returncode == 0 and tar_path.stat().st_size > 0:
                    staged.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(tar_path, "r:*") as archive:
                        for member in archive.getmembers():
                            target = (staged / member.name).resolve()
                            if not target.is_relative_to(staged.resolve()) or member.issym() or member.islnk():
                                raise ValueError(f"设备热更压缩流包含不安全条目：{member.name}")
                        archive.extractall(staged, filter="data")
                    if (staged / "fingerprint.json").is_file():
                        pulled = True
                        break
                    shutil.rmtree(staged, ignore_errors=True)
        if not pulled:
            raise RuntimeError(
                f"无法从设备读取 {package} 的 update 目录（需先启动一次原游戏完成 {VERSION} 热更，并具备 adb root 或 su 权限）"
            )
        version = verify_resources(staged)
        staged.rename(destination)
    return {"path": str(destination), "version": version, "fingerprint_sha256": FINGERPRINT}


def pull_all(
    *,
    adb_bin: str | None = None,
    serial: str | None = None,
    package: str = DEFAULT_PACKAGE,
    apk_out: Path | None = None,
    update_out: Path | None = None,
    skip_apk: bool = False,
    skip_update: bool = False,
) -> dict[str, object]:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+", package):
        raise ValueError("Android 包名格式不正确")
    serial = serial or os.environ.get("CR_ADB_SERIAL")
    user_dir = ROOT / "user-provided"
    apk_target = (apk_out or (user_dir / "nulls-royale.apk")).expanduser().absolute()
    update_target = (update_out or (user_dir / "runtime-update")).expanduser().absolute()
    if skip_apk and skip_update:
        raise ValueError("不能同时跳过底包和资源")
    if not skip_update and (update_target.exists() or update_target.is_symlink()):
        raise FileExistsError(f"保留现有资源，请指定新的 --update-out 目录 {update_target}")
    summary = {"package": package}
    if not skip_apk:
        summary["base_apk"] = pull_apk(resolve_adb(adb_bin), serial, package, apk_target)
        profile = PROFILES[summary["base_apk"]["libg_sha256"]]
    else:
        cfg = load() if apk_out is None else {"base_apk": apk_target, "explicit_base": True}
        apk_target = cfg["base_apk"]
        profile = (PROFILES[verify_base(apk_target)["libg_sha256"]]
                   if cfg.get("explicit_base") or apk_target.is_file() else V15)
    summary["expected_libg_sha256"] = profile.libg_sha256
    if not skip_update:
        if profile == V16:
            # 这份精确底包可独立提供全部资源，不需要读取设备私有目录。
            cfg = {"base_apk": apk_target, "runtime_update": None}
            report, files = runtime_inputs(cfg, profile, collect=True)
            update_target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=update_target.parent) as temp:
                staged = Path(temp) / "runtime-update"
                for name, data in files.items():
                    target = staged / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                verify_resources(staged, profile)
                staged.rename(update_target)
            summary["runtime_update"] = dict(report, path=str(update_target))
        else:
            summary["runtime_update"] = pull_update(resolve_adb(adb_bin), serial, package, update_target)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", help="指定 adb 可执行文件路径")
    parser.add_argument("--serial", help="指定 Android 设备序列号（如 127.0.0.1:16384）")
    parser.add_argument("--package", default=DEFAULT_PACKAGE, help="设备上的底包包名")
    parser.add_argument("--apk-out", type=Path, help="拉取底包保存路径（默认 user-provided/nulls-royale.apk）")
    parser.add_argument("--update-out", type=Path, help="拉取热更保存目录（默认 user-provided/runtime-update）")
    parser.add_argument("--skip-apk", action="store_true", help="仅拉取 runtime-update 热更目录")
    parser.add_argument("--skip-update", action="store_true", help="仅拉取底包 APK")
    args = parser.parse_args()
    result = pull_all(
        adb_bin=args.adb,
        serial=args.serial,
        package=args.package,
        apk_out=args.apk_out,
        update_out=args.update_out,
        skip_apk=args.skip_apk,
        skip_update=args.skip_update,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
