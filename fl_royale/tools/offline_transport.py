"""定位原始 Android 工作类，避免离线构建误改同名 Handler。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from engine_profiles import V16


def http_worker(decoded: Path) -> tuple[Path, str, str]:
    version = (decoded / "apktool.yml").read_text(encoding="utf-8")
    v16 = bool(re.search(r"^  versionName: 16\.635\.1$", version, re.M))
    short = "n" if v16 else "m"
    owner = f"Lp/{short};"
    path = decoded / f"smali/p/{short}.smali"
    text = path.read_text(encoding="utf-8")
    if v16:
        with (decoded / "lib/arm64-v8a/libg.so").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != V16.libg_sha256:
                raise ValueError("Android 版本标识与 ARM64 引擎不匹配")
        if hashlib.sha256(text.encode()).hexdigest() != "64f73082adb582b38f654b4f0d47468956e763d9b2296736bd9631fed2091f53":
            raise ValueError("16.635.1 的请求处理类内容发生变化")
    if (f".class public final {owner}" not in text or "NativeHTTPConnection" not in text
            or ".catch Ljava/io/IOException;" not in text or text.count(".method public final run()V") != 1):
        raise ValueError("离线请求处理类结构不匹配")
    return path, owner, text
