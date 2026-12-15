"""将已核验的本机 16 版 APK 内容与独立 ARM64 自检入口合成，保留原始 DEX 和原生库。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import zipfile

from engine_profiles import V16
from package_runtime_update import ENGINE, MANIFEST, SCDB, sha256, verify_base


def merge_engine(base: Path, carrier: Path, unsigned: Path) -> dict[str, str]:
    """保留原始游戏的资源表、代码和原生库，入口和权限由无网络的自检包提供。"""
    if verify_base(base)["apk_sha256"] != V16.pristine_sha256:
        raise ValueError("引擎自检只支持已核验的 16.635.1 原始 APK")
    expected = {}
    with zipfile.ZipFile(carrier) as runtime, zipfile.ZipFile(base) as game:
        dex = [n for n in runtime.namelist() if re.fullmatch(r"classes[0-9]*\.dex", n)]
        target_dex = f"classes{len(dex) + 1}.dex"
        if (not dex or target_dex in runtime.namelist() or any(n.startswith("res/") for n in runtime.namelist())
                or [n for n in game.namelist() if n.endswith(".dex")] != ["classes.dex"]):
            raise ValueError("自检运行时 DEX 布局异常")
        with zipfile.ZipFile(unsigned, "x") as out:
            for src in (runtime, game):
                for entry in src.infolist():
                    name = entry.filename
                    if src is game:
                        if name == "classes.dex":
                            name = target_dex
                        elif name != "resources.arsc" and not name.startswith(("assets/", "lib/arm64-v8a/", "res/", "kotlin/")):
                            continue
                    elif name == "resources.arsc" or re.fullmatch(r"META-INF/[^/]+\.(?:MF|SF|RSA|DSA|EC)", name, re.I):
                        continue
                    if entry.is_dir():
                        continue
                    if name in expected or name.endswith("/libcrprobe.so"):
                        raise ValueError(f"自检包包含重复条目或旧桥 {name}")
                    info = zipfile.ZipInfo(name)
                    info.compress_type = entry.compress_type
                    h = hashlib.sha256()
                    with src.open(entry) as inp, out.open(info, "w") as dest:
                        while chunk := inp.read(1024 * 1024):
                            h.update(chunk)
                            dest.write(chunk)
                    expected[name] = h.hexdigest()
    if ("resources.arsc" not in expected or expected[ENGINE] != V16.libg_sha256 or expected[MANIFEST] != V16.fingerprint_sha256
            or expected[SCDB] != V16.scdb_sha256 or sha256(base) != V16.pristine_sha256):
        raise ValueError("合成期间引擎或资源发生变化")
    return expected


def verify_engine_check(path: Path, expected: dict[str, str]) -> None:
    with zipfile.ZipFile(path) as apk:
        names = apk.namelist()
        abis = {n.split("/")[1] for n in names if n.startswith("lib/")}
        if (abis != {"arm64-v8a"} or len(names) != len(set(names))
                or any(n.endswith("/libcrprobe.so") for n in names)):
            raise ValueError("引擎自检包架构或条目异常")
        for name, digest in expected.items():
            with apk.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"自检包条目摘要异常 {name}")
