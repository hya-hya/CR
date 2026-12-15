"""本地构建路径解析（支持 Linux / macOS / Windows 跨平台）。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def is_windows() -> bool:
    return os.name == "nt"


def resolve_tool(directory: Path, name: str, *windows_exts: str) -> Path:
    """按当前平台解析目录内的可执行文件路径。"""
    if is_windows():
        for ext in windows_exts:
            candidate = directory / f"{name}{ext}"
            if candidate.exists():
                return candidate
        if windows_exts:
            return directory / f"{name}{windows_exts[0]}"
    return directory / name


def detect_ndk_host_tag(ndk_root: Path) -> str:
    """解析 NDK LLVM 工具链的宿主平台目录名。"""
    prebuilt = ndk_root / "toolchains" / "llvm" / "prebuilt"
    if is_windows():
        preferred = ["windows-x86_64"]
    elif sys.platform == "darwin":
        machine = platform.machine().lower()
        preferred = ["darwin-arm64", "darwin-x86_64"] if machine in {"arm64", "aarch64"} else ["darwin-x86_64"]
    else:
        preferred = ["linux-x86_64"]
    for tag in preferred:
        if (prebuilt / tag).is_dir():
            return tag
    return preferred[0]


def _detect_java_home() -> str | None:
    env_java = os.environ.get("JAVA_HOME")
    if env_java:
        return env_java
    if not is_windows():
        for pattern in ("/usr/lib/jvm/java-17-openjdk-*", "/usr/lib/jvm/temurin-17-*"):
            matches = sorted(Path("/").glob(pattern.lstrip("/")))
            for candidate in matches:
                if (candidate / "bin" / "java").is_file():
                    return str(candidate)
    java_bin = shutil.which("java")
    if java_bin:
        resolved = Path(java_bin).resolve()
        if resolved.parent.name == "bin":
            return str(resolved.parent.parent)
    return None


def _detect_android_sdk() -> str:
    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        value = os.environ.get(env_key)
        if value:
            return value
    if is_windows():
        return str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Android/Sdk")
    if sys.platform == "darwin":
        return str(Path.home() / "Library/Android/sdk")
    return str(Path.home() / "Android/Sdk")


def load() -> dict:
    path = Path(os.environ.get("FL_BUILD_CONFIG", ROOT / "build.local.json")).resolve()
    if not path.is_file() and not os.environ.get("FL_BUILD_CONFIG"):
        path = ROOT / "build.example.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))

    def local(value: str) -> Path:
        expanded = Path(os.path.expandvars(value)).expanduser()
        return (path.parent / expanded).resolve() if not expanded.is_absolute() else expanded.resolve()

    sdk = local(data.get("android_sdk") or _detect_android_sdk())
    java = data.get("java_home") or _detect_java_home()
    if not java:
        raise ValueError("Set java_home in build.local.json or set JAVA_HOME to JDK 17.")
    java_home = local(java)
    build_tools = sdk / "build-tools" / data.get("build_tools_version", "36.1.0")
    ndk = sdk / "ndk" / data.get("ndk_version", "27.3.13750724")
    ndk_host = detect_ndk_host_tag(ndk)
    ndk_bin = ndk / "toolchains" / "llvm" / "prebuilt" / ndk_host / "bin"

    def default_base_apk() -> Path:
        if data.get("base_apk"):
            return local(data["base_apk"])
        for candidate in (
            "user-provided/nulls-royale.apk",
            "user-provided/NullsRoyale_16.635.1.apk",
            "user-provided/base.apk",
            "user-provided/cr-ai-offline-cache.apk",
            "user-provided/cr-ai-offline.apk",
        ):
            resolved = local(candidate)
            if resolved.is_file():
                return resolved
        return local("user-provided/nulls-royale.apk")

    result = {
        "base_apk": default_base_apk(),
        "explicit_base": bool(data.get("base_apk")),
        "runtime_update": local(data.get("runtime_update") or "user-provided/runtime-update"),
        "explicit_update": data.get("runtime_update") not in (None, "", "user-provided/runtime-update"),
        "java_home": java_home,
        "java": resolve_tool(java_home / "bin", "java", ".exe"),
        "javac": resolve_tool(java_home / "bin", "javac", ".exe"),
        "keytool": resolve_tool(java_home / "bin", "keytool", ".exe"),
        "android_sdk": sdk,
        "build_tools": build_tools,
        "aapt": resolve_tool(build_tools, "aapt", ".exe"),
        "aapt2": resolve_tool(build_tools, "aapt2", ".exe"),
        "d8": resolve_tool(build_tools, "d8", ".bat"),
        "zipalign": resolve_tool(build_tools, "zipalign", ".exe"),
        "apksigner": resolve_tool(build_tools, "apksigner", ".bat"),
        "apksigner_jar": build_tools / "lib/apksigner.jar",
        "ndk": ndk,
        "ndk_clangxx": resolve_tool(ndk_bin, "aarch64-linux-android24-clang++", ".cmd", ".exe"),
        "gradlew": resolve_tool(ROOT / "android_runtime_smoke", "gradlew", ".bat"),
        "python": Path(sys.executable),
        "apktool": ROOT / "build/tools/apktool_2.12.1.jar",
        "keystore": local(data["keystore"]) if data.get("keystore") else ROOT / "build/signing/fl-royale.keystore",
        "password_file": local(data["password_file"]) if data.get("password_file") else ROOT / "build/signing/password.txt",
        "key_alias": data.get("key_alias", "fl-royale"),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(load(), default=str, indent=2))
