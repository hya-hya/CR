"""构建内置本仓自训 V4 模型、采用皇室战争原版界面与原版引擎的独立离线 APK (com.firstlight.offline)。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_config import is_windows, load
from export_models import prepare
from fl_royale.models import add_model_arguments, digest, local_catalog
from engine_profiles import PROFILES, V15, V16, require_battle_bridge
from package_runtime_update import package_update, runtime_inputs, verify_base, verify_resources
from patch_base_bootstrap import patch_decoded_base

BUILD = ROOT / "build"
ANDROID = ROOT / "android_runtime_smoke"
AAR = BUILD / "tools/onnxruntime-android-1.30.0.aar"
APKTOOL_SHA = "66cf4524a4a45a7f56567d08b2c9b6ec237bcdd78cee69fd4a59c8a0243aeafa"
AAR_SHA = "e7fb945e402205f6db858d65bb78d2bdb0812317b383976c9e3bceb4862c73f1"

APKTOOL_URL = "https://github.com/iBotPeaches/Apktool/releases/download/v2.12.1/apktool_2.12.1.jar"
ORT_AAR_URL = "https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.30.0/onnxruntime-android-1.30.0.aar"
REQUIRED_PY_MODULES = ("numpy", "orjson", "sc_compression", "zstandard", "torch", "onnx", "onnxruntime", "onnxscript")
PACKAGE_NAME = "com.firstlight.offline"
PPO_PACKAGE = "com.firstlight.ppo"
DEFAULT_APK_NAME = "fl-royale.apk"


def ppo_runtime_hashes(base_apk: Path) -> dict[str, str]:
    """复算引擎展开到本地后的资源指纹。只接受斜杠转义的等价转换。"""
    with zipfile.ZipFile(base_apk) as archive:
        source = archive.read("assets/fingerprint.json")
    normalized = source.replace(b"\\/", b"/")
    if hashlib.sha256(source).hexdigest() != V16.fingerprint_sha256 or json.loads(source) != json.loads(normalized):
        raise ValueError("训练包资源指纹与 16.635.1 底包不符")
    return {
        "content_sha256": V16.scdb_sha256,
        "source_fingerprint_sha256": V16.fingerprint_sha256,
        "runtime_fingerprint_sha256": hashlib.sha256(normalized).hexdigest(),
    }


def run(*args: object, cwd: Path = ROOT) -> None:
    command = [str(arg) for arg in args]
    rendered = subprocess.list2cmdline(command) if is_windows() else shlex.join(command)
    print("+ " + rendered, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def ensure_tool(url: str, target: Path, expected: str, offline: bool) -> None:
    if target.is_file():
        if digest(target) != expected:
            raise ValueError(f"本地工具摘要不匹配 {target}")
        return
    if offline:
        raise FileNotFoundError(f"缺少离线构建依赖 {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if digest(path) != expected:
            raise ValueError(f"构建依赖摘要不匹配 {target.name}")
        path.replace(target)


def probe_path_for(profile, *, ppo=False) -> Path:
    if ppo:
        if profile != V16:
            raise ValueError("离线 PPO 仅支持 16.635.1")
        return BUILD / "libcrprobe-v16-ppo.so"
    return BUILD / ("libcrprobe-v16.so" if profile == V16 else "libcrprobe-local-app.so")


def compile_probe(config: dict, library: Path, profile=V15) -> None:
    run(sys.executable, "-B", ROOT / "tools/generate_local_cards.py")
    probe = ROOT / "baseline/native_runner/probe"
    compiler = config["ndk_clangxx"]
    if not compiler.is_file():
        raise FileNotFoundError(f"NDK C++ 编译器不存在: {compiler}")
    library.parent.mkdir(parents=True, exist_ok=True)
    if profile == V16:
        ppo = config.get("ppo", False)
        run(
            compiler, "-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra",
            f'-DFIRSTLIGHT_PACKAGE_NAME="{PPO_PACKAGE if ppo else PACKAGE_NAME}"',
            *(["-DFIRSTLIGHT_PPO=1"] if ppo else []),
            "-I", probe,
            "-shared", "-Wl,-z,max-page-size=16384", "-o", library,
            probe / "cr_probe_v16.cpp", probe / "battle_picker_bridge.cpp",
            probe / "native_call_arm64.S",
            "-llog", "-ldl",
        )
        return
    run(
        compiler, "-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra",
        "-DFIRSTLIGHT_LOCAL_APP=1", "-DFIRSTLIGHT_ENABLE_COLD_CLONE_DIAGNOSTIC=1",
        "-shared", "-Wl,-z,max-page-size=16384", "-o", library,
        probe / "cr_replay_probe.cpp", probe / "battle_picker_bridge.cpp",
        probe / "native_touch_interceptor.cpp", probe / "native_call_arm64.S",
        probe / "remaining_runtime_arm64.S",
        ROOT / "research/snapshot_bootstrap_review/cold_clone_diagnostic.cpp",
        "-llog", "-ldl", "-lz",
    )


def check_environment(config: dict, catalog, *, emit_json: bool = True) -> tuple[int, dict]:
    checks: dict[str, dict] = {}

    def check(key: str, fn):
        try:
            extra = fn()
            entry = {"ok": True}
            if isinstance(extra, dict):
                entry.update(extra)
            checks[key] = entry
        except (ValueError, FileNotFoundError, OSError, KeyError, zipfile.BadZipFile) as error:
            checks[key] = {"ok": False, "error": str(error)}

    required = ("java", "javac", "keytool", "gradlew", "aapt", "aapt2", "apksigner_jar", "ndk_clangxx", "zipalign", "d8")
    for key in required:
        checks[key] = {"ok": config[key].is_file(), "path": str(config[key])}
    sdk = config["android_sdk"] / "platforms/android-34/android.jar"
    checks["sdk"] = {"ok": sdk.is_file(), "path": str(sdk)}
    for name in REQUIRED_PY_MODULES:
        checks[f"python:{name}"] = {"ok": importlib.util.find_spec(name) is not None}
    check("onnxruntime", lambda: ensure_tool(ORT_AAR_URL, AAR, AAR_SHA, True))
    check("apktool", lambda: ensure_tool(APKTOOL_URL, config["apktool"], APKTOOL_SHA, True))

    models: dict[str, dict] = {}
    for spec in catalog.models:
        check(spec.id, lambda s=spec: (s.verify(), {"checkpoint": str(s.checkpoint), "sha256": s.sha256})[1])
        models[spec.id] = checks.pop(spec.id)

    game_inputs: dict[str, dict] = {}
    check("base_apk", lambda: {"path": str(config["base_apk"]), **verify_base(config["base_apk"])})
    game_inputs["base_apk"] = base = checks.pop("base_apk")
    profile = PROFILES.get(base.get("libg_sha256"))
    if profile is None:
        game_inputs["runtime_update"] = {"ok": False, "error": "底包未通过校验，无法确定对应资源版本"}
        bridge = {"ok": False, "error": "无法确定引擎构建"}
    else:
        check("runtime_update", lambda: runtime_inputs(config, profile)[0])
        game_inputs["runtime_update"] = checks.pop("runtime_update")
        check("native_bridge", lambda: require_battle_bridge(profile))
        bridge = checks.pop("native_bridge")
        bridge.update(target_version=profile.apk_version,
                      supported_version=profile.apk_version if profile in (V15, V16) else V15.apk_version,
                      engine_build_id=profile.build_id, ruleset_id=profile.ruleset_id)

    active_profile = profile or V15
    probe_lib = probe_path_for(active_profile)
    carrier_apk = ANDROID / "localapp/build/outputs/apk/release/localapp-release-unsigned.apk"
    exported_manifest = BUILD / "android_model_catalog.json"
    prepared = {
        "models_exported": exported_manifest.is_file(),
        "probe_compiled": probe_lib.is_file(),
        "probe_target_version": active_profile.apk_version,
        "android_runtime_built": carrier_apk.is_file(),
    }

    tools_ok = all(c["ok"] for c in checks.values())
    models_ok = all(c["ok"] for c in models.values())
    game_ok = all(c["ok"] for c in game_inputs.values())
    payload = {
        "toolchain_ready": tools_ok,
        "models_ready": models_ok,
        "game_inputs_ready": game_ok,
        "native_bridge": bridge,
        "inputs_ready": models_ok and game_ok and bridge["ok"],
        "prepared_artifacts": prepared,
        "toolchain": checks,
        "models": models,
        "game_inputs": game_inputs,
    }
    if emit_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return (0 if tools_ok and payload["inputs_ready"] else 1), payload


def offline_wheels(*, compat: bool = False) -> Path:
    hashes = json.loads((ROOT / "config/android-wheels.json").read_text(encoding="utf-8"))
    required = {k: v for k, v in hashes.items() if compat or "arm64_v8a" in k}
    folder = BUILD / "android-wheels"
    folder.mkdir(exist_ok=True)
    if "PIP_CACHE_DIR" in os.environ:
        cache = Path(os.environ["PIP_CACHE_DIR"])
    elif is_windows():
        cache = Path(os.environ["LOCALAPPDATA"]) / "pip/Cache"
    elif sys.platform == "darwin":
        cache = Path.home() / "Library/Caches/pip"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pip"
    for name, expected in required.items():
        path = folder / name
        if not path.is_file():
            project = name.split("-")[0].replace("_", "-")
            url = f"https://chaquo.com/pypi-13.1/{project}/{name}"
            key = hashlib.sha224(url.encode()).hexdigest()
            candidate = (cache / "http-v2").joinpath(*key[:5], key + ".body")
            if candidate.is_file() and digest(candidate) == expected:
                shutil.copyfile(candidate, path)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"离线安卓依赖缺少或摘要不匹配 {path}")
    for wheel in folder.glob("*.whl"):
        if wheel.name not in hashes or digest(wheel) != hashes[wheel.name]:
            raise ValueError(f"离线安卓依赖目录包含未校验文件 {wheel}")
    return folder


def assemble_runtime(config: dict, offline: bool, profile=V15) -> Path:
    os.environ["FL_BUILD_TOOLS_VERSION"] = config["build_tools"].name
    run(sys.executable, "-B", ROOT / "tools/stage_mobile_semantics.py", "--engine", profile.libg_sha256)
    args: list[str] = []
    task = ":localapp:assembleRelease"
    if offline:
        task = ":localapp:packageRelease"
        args.extend(("--offline", "-Pwheelhouse=" + str(offline_wheels())))
        print("使用离线 release 打包任务构建端上 Chaquopy + ORT 运行时。")
    run(config["gradlew"], task, "--console=plain", *args, cwd=ANDROID)
    return ANDROID / "localapp/build/outputs/apk/release/localapp-release-unsigned.apk"


def verify_runtime(path: Path, report: dict, abis: set[str], *, profile=None) -> None:
    """核对实际归档的模型、张量接口、原生 ABI 和生成的规则配置。"""
    with zipfile.ZipFile(path) as apk:
        names = set(apk.namelist())
        found = {name.split("/")[1] for name in names if name.startswith("lib/")}
        if found != abis or len(names) != len(apk.namelist()):
            raise ValueError(f"端上运行时 ABI 或条目异常 {sorted(found)}")
        if any(n.endswith(("/libcrprobe.so", ".pt")) for n in names):
            raise ValueError("端上运行时混入了旧桥或原始权重")
        libs = ["libonnxruntime.so", "libonnxruntime4j_jni.so"]
        if profile:
            libs.extend(("libpython3.12.so", "libchaquopy_java.so"))
            with zipfile.ZipFile(io.BytesIO(apk.read("assets/chaquopy/app.imy"))) as module:
                source = module.read("fl_royale/runtime_profile.py").decode("utf-8").splitlines()
                if source != [f'APK_VERSION = "{profile.apk_version}"', f'RULESET_ID = "{profile.ruleset_id}"']:
                    raise ValueError("端上规则配置与底包不一致")
        for abi in abis:
            for so in libs:
                if f"lib/{abi}/{so}" not in names:
                    raise ValueError(f"端上运行时缺少 {abi}/{so}")
        verify_model_assets(apk, report)


def verify_model_assets(apk: zipfile.ZipFile, report: dict) -> None:
    expected = {f'assets/firstlight/models/{row["id"]}/{name}': sha
                for row in report["models"] for name, sha in row["files"].items()}
    bundled = {s for s in apk.namelist() if s.startswith("assets/firstlight/models/") and not s.endswith("/")}
    if bundled != set(expected):
        raise ValueError("APK 模型文件清单与本次导出不符")
    expected["assets/firstlight/ai_catalog.json"] = digest(BUILD / "android-assets/firstlight/ai_catalog.json")
    for name, sha in expected.items():
        with apk.open(name) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"APK 模型摘要异常 {name}")


def build_runtime_check(config: dict, catalog, *, force_models: bool, offline: bool,
                        with_engine: bool = False) -> Path:
    """生成独立自检包，复用实际的资源安装器与 V4 端上推理实现。"""
    from fl_royale.research.mobile_inference.export_catalog_onnx import write_device_reference

    ensure_tool(ORT_AAR_URL, AAR, AAR_SHA, offline)
    report = prepare(catalog, force=force_models)
    package_update(config=config)
    run(sys.executable, "-B", ROOT / "tools/stage_mobile_semantics.py", "--engine", V16.libg_sha256)
    dest = BUILD / f"compat-{V16.apk_version}"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        assets = Path(temp) / "firstlight"
        assets.mkdir()
        write_device_reference(catalog.select(), assets / "parity.bin")
        pack = BUILD / "resource-pack"
        shutil.copyfile(pack / "runtime_update.zip", assets / "runtime_update.zip")
        shutil.copyfile(pack / "runtime_update.asset_manifest.json", assets / "runtime_update.manifest.json")
        args = ["-PflCompat=" + temp, "--console=plain"]
        if with_engine:
            args.append("-PflCheckEngine")
        if offline:
            args.extend(("--offline", "-Pwheelhouse=" + str(offline_wheels(compat=not with_engine))))
        os.environ["FL_BUILD_TOOLS_VERSION"] = config["build_tools"].name
        if with_engine:
            args.insert(0, ":ortservice:packageRelease")
        task = ":localapp:packageDebug" if offline else ":localapp:assembleDebug"
        run(config["gradlew"], task, *args, cwd=ANDROID)
        apk = ANDROID / "localapp/build/outputs/apk/debug/localapp-debug.apk"
        package = "com.firstlight.runtimecheck"
        if with_engine:
            from engine_check import merge_engine, verify_engine_check
            package = "com.firstlight.enginecheck"
            service = ANDROID / "ortservice/build/outputs/apk/release/ortservice-release-unsigned.apk"
            signed_service = Path(temp) / "fl-ort-x86_64.apk"
            sign(config, service, signed_service)
            verify_runtime(signed_service, report, {"x86_64"})
            service_info = subprocess.check_output([config["aapt2"], "dump", "badging", signed_service], text=True)
            if ("package: name='com.firstlight.ortservice'" not in service_info
                    or "native-code: 'x86_64'" not in service_info or "android.permission.INTERNET" in service_info):
                raise ValueError("本机推理服务包名、ABI 或网络权限异常")
            unsigned, aligned = Path(temp) / "unsigned.apk", Path(temp) / "aligned.apk"
            expected = merge_engine(config["base_apk"], apk, unsigned)
            run(config["zipalign"], "-P", "16", "4", unsigned, aligned)
            apk = Path(temp) / "signed.apk"
            sign(config, aligned, apk)
            verify_engine_check(apk, expected)
        else:
            run(config["java"], "-jar", config["apksigner_jar"], "verify", apk)
        verify_runtime(apk, report, {"arm64-v8a"} if with_engine else {"arm64-v8a", "x86_64"}, profile=V16)
        badging = subprocess.check_output([config["aapt2"], "dump", "badging", apk], text=True)
        if (f"package: name='{package}'" not in badging or
                "launchable-activity: name='com.firstlight.localruntime.CompatActivity'" not in badging or
                "android.permission.INTERNET" in badging):
            raise ValueError("自检包的应用标识、入口或网络权限异常")
        with zipfile.ZipFile(apk) as archive:
            if not with_engine and any(n.endswith(("/libg.so", "/libcrprobe.so")) for n in archive.namelist()):
                raise ValueError("自检包不允许包含游戏引擎或对战桥")
            for path in assets.iterdir():
                with archive.open("assets/firstlight/" + path.name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest(path):
                        raise ValueError(f"自检包资源摘要异常 {path.name}")
        target = dest / ("fl-engine-check.apk" if with_engine else "fl-runtime-check.apk")
        staged = Path(temp) / target.name
        shutil.copyfile(apk, staged)
        if with_engine:
            signed_service.replace(dest / signed_service.name)
        staged.replace(target)
    return target


def build_stock_offline_apk(config: dict, work: Path, runtime_apk: Path, probe_library: Path,
                            *, archives: Path | None = None) -> tuple[Path, dict]:
    python, java, apktool = sys.executable, config["java"], config["apktool"]
    base_info = verify_base(config["base_apk"])
    profile = PROFILES[base_info["libg_sha256"]]
    require_battle_bridge(profile)
    resource_manifest = package_update(config=config)
    if not probe_library.is_file():
        compile_probe(config, probe_library, profile)
    decoded, runtime = work / "decoded", work / "runtime"
    run(java, "-jar", apktool, "decode", config["base_apk"], "--output", decoded)
    if digest(decoded / "lib/arm64-v8a/libg.so") != profile.libg_sha256:
        raise ValueError("解包后的原生引擎摘要不匹配")
    # ARM64 运行时没有 32 位库，不能保留底包中不完整的其他架构。
    for abi in (decoded / "lib").iterdir():
        if abi.is_dir() and abi.name != "arm64-v8a":
            shutil.rmtree(abi)
    bootstrap_receipt = patch_decoded_base(decoded)
    (work / "bootstrap.json").write_text(json.dumps(bootstrap_receipt, indent=2) + "\n", encoding="utf-8")
    probe_target = decoded / "lib/arm64-v8a/libcrprobe.so"
    probe_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(probe_library, probe_target)
    run(java, "-jar", apktool, "decode", runtime_apk, "--no-res", "--output", runtime)
    for script, args, name in (
        ("tools/patch_ort_worker.py", ["--smoke-decoded", runtime], "ort"),
        ("resource_bootstrap/patch_decoded.py", [], "resources"),
        ("tools/patch_local_runtime.py", ["--runtime-decoded", runtime], "runtime"),
        ("tools/patch_app_identity.py", ["--ppo"] if config.get("ppo") else [], "identity"),
    ):
        run(python, "-B", ROOT / script, "--decoded", decoded, *args, "--receipt", work / f"{name}.json")
    archive_dir = archives or work
    run(java, "-jar", apktool, "build", decoded, "--output", archive_dir / "unsigned.apk")
    run(config["zipalign"], "-f", "-p", "4", archive_dir / "unsigned.apk", archive_dir / "aligned.apk")
    return archive_dir / "aligned.apk", {
        "base": base_info,
        "bootstrap": bootstrap_receipt["mode"],
        "probe_sha256": digest(probe_library),
        "resource_bundle_sha256": resource_manifest["bundle_sha256"],
    }


def sign(config: dict, source: Path, target: Path) -> None:
    key, password = config["keystore"], config["password_file"]
    if key.exists() and not password.is_file():
        raise FileNotFoundError(f"已有签名密钥，缺少对应密码文件 {password}")
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True)
        password.parent.mkdir(parents=True, exist_ok=True)
        if not password.exists():
            fd = os.open(password, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as stream:
                stream.write(secrets.token_urlsafe(32) + "\n")
        run(
            config["keytool"], "-genkeypair", "-noprompt", "-keystore", key, "-alias", config["key_alias"],
            "-keyalg", "RSA", "-keysize", "3072", "-validity", "10000",
            "-storepass:file", password, "-keypass:file", password, "-dname", "CN=FL Royale Local Build",
        )
        key.chmod(0o600)
    signer = [config["java"], "-jar", config["apksigner_jar"]]
    run(*signer, "sign", "--ks", key, "--ks-key-alias", config["key_alias"], "--ks-pass", f"file:{password}",
        "--out", target, source)
    run(*signer, "verify", "--verbose", target)


def inspect_apk(config: dict, path: Path, package: str, report: dict, probe_sha256: str, profile=V15) -> None:
    def dump(*args: str) -> str:
        return subprocess.check_output([config["aapt2"], "dump", *args, path]).decode("utf-8", "replace")

    badging = dump("badging")
    manifest = dump("xmltree", "--file", "AndroidManifest.xml")
    if (
        f"package: name='{package}'" not in badging
        or "launchable-activity: name='com.firstlight.offline.ResourceBootstrapActivity'" not in badging
        or "android.permission.INTERNET" in manifest
        or "ai.onnxruntime.TelemetryInitializer" in manifest
    ):
        raise ValueError("构建包身份、启动入口、离线权限或遥测初始化项检查未通过")

    with zipfile.ZipFile(path) as apk:
        entries = set(apk.namelist())
        if len(entries) != len(apk.namelist()):
            raise ValueError("APK 内有重复文件")
        if any(p.endswith((".pt", "index.html", "app.js", "style.css")) for p in entries):
            raise ValueError("APK 混入了原始训练权重或非原版网页文件")
        abis = {p.split("/")[1] for p in entries if p.startswith("lib/") and len(p.split("/")) > 2}
        if abis != {"arm64-v8a"}:
            raise ValueError(f"原版离线 APK 只能包含 arm64-v8a 原生库（防止 x86_64 转译设备选错 ABI），实测：{sorted(abis)}")
        for so in ("libg.so", "libcrprobe.so", "libonnxruntime.so", "libonnxruntime4j_jni.so",
                   "libpython3.12.so", "libchaquopy_java.so"):
            if f"lib/arm64-v8a/{so}" not in entries:
                raise ValueError(f"缺少原版端上核心原生库 lib/arm64-v8a/{so}")

        expected = {
            "lib/arm64-v8a/libg.so": profile.libg_sha256,
            "lib/arm64-v8a/libcrprobe.so": probe_sha256,
            "assets/firstlight/runtime_update.zip": digest(BUILD / "resource-pack/runtime_update.zip"),
            "assets/firstlight/runtime_update.manifest.json": digest(
                BUILD / "resource-pack/runtime_update.asset_manifest.json"
            ),
        }
        verify_model_assets(apk, report)
        for name, sha in expected.items():
            with apk.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"打包后的文件摘要不匹配 {name}")


def apply_overrides(config: dict, *, base_apk: Path | None = None, runtime_update: Path | None = None) -> dict:
    updated = dict(config)
    if base_apk is not None:
        updated["base_apk"] = base_apk.expanduser().resolve()
        updated["explicit_base"] = True
    if runtime_update is not None:
        updated["runtime_update"] = runtime_update.expanduser().resolve()
        updated["explicit_update"] = True
    return updated


def build_ort_service_apk(config: dict, report: dict, output: Path, *, offline: bool) -> Path:
    """使用同一签名构建伴生 x86_64 推理服务 APK（供 Waydroid x86_64 宿主绑定）。"""
    os.environ["FL_BUILD_TOOLS_VERSION"] = config["build_tools"].name
    args = ["-PflCheckEngine", "--console=plain"]
    if offline:
        args.append("--offline")
    run(config["gradlew"], ":ortservice:packageRelease", *args, cwd=ANDROID)
    service = ANDROID / "ortservice/build/outputs/apk/release/ortservice-release-unsigned.apk"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        signed = Path(temp) / output.name
        sign(config, service, signed)
        verify_runtime(signed, report, {"x86_64"})
        info = subprocess.check_output([config["aapt2"], "dump", "badging", signed], text=True)
        if ("package: name='com.firstlight.ortservice'" not in info
                or "native-code: 'x86_64'" not in info or "android.permission.INTERNET" in info):
            raise ValueError("伴生推理服务包名、ABI 或网络权限异常")
        signed.replace(output)
    return output


def prepare_runtime_artifacts(config: dict, catalog, *, force_models: bool = False, offline: bool = False,
                              profile=V15) -> dict:
    BUILD.mkdir(exist_ok=True)
    ensure_tool(ORT_AAR_URL, AAR, AAR_SHA, offline)
    report = prepare(catalog, force=force_models)
    probe_library = None
    if profile in (V15, V16):
        probe_library = probe_path_for(profile, ppo=config.get("ppo", False))
        compile_probe(config, probe_library, profile)
    runtime_apk = assemble_runtime(config, offline, profile)
    verify_runtime(runtime_apk, report, {"arm64-v8a"}, profile=profile)
    return {
        "report": report,
        "probe_library": probe_library,
        "probe_sha256": digest(probe_library) if probe_library else None,
        "runtime_apk": runtime_apk,
        "runtime_apk_sha256": digest(runtime_apk),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--config", type=Path, help="构建配置文件路径（默认 fl_royale/build.local.json）")
    parser.add_argument("--base-apk", type=Path, help="指定已核验的 15.535.13 或 16.635.1 ARM64 单包")
    parser.add_argument("--runtime-update", type=Path, help="指定配套热更目录，16.635.1 默认使用包内资源")
    parser.add_argument("--output", type=Path, help="签名 APK 的输出路径（默认 dist/fl-royale.apk）")
    parser.add_argument("--rebuild", action="store_true", help="校验旧回执后原子替换已有成品")
    parser.add_argument("--with-engine", action="store_true", help="在独立自检包中验证原始 ARM64 库的加载")
    parser.add_argument("--launch", action="store_true", help="安装并启动独立自检包，检查本次进程日志")
    parser.add_argument("--start-client", action="store_true", help="自检通过后启动原始 GameApp 并检查本次客户端进程")
    parser.add_argument("--adb", help="指定 SDK adb 路径")
    parser.add_argument("--serial", help="指定 SDK adb 设备序列号")
    parser.add_argument("--legacy", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--offline", action="store_true", help="仅使用本机工具、轮子与 Gradle 缓存")
    parser.add_argument("--ppo", action="store_true", help="构建独立的 16.635.1 双边离线训练包")
    parser.add_argument("--export-models", action="store_true", help="强制重新导出本仓自训 V4 模型")
    parser.add_argument("--keep-build-work", action="store_true", help="保留本次 APK 解包与合成中间目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-env", action="store_true", help="核查工具链、自训模型、原版底包与热更输入")
    mode.add_argument("--probe-only", action="store_true", help="仅用 NDK 编译原版 C++/ARM64 桥接库")
    mode.add_argument("--models-only", action="store_true", help="仅导出本仓自训 V4 模型并做 Torch/ORT 对齐校验")
    mode.add_argument("--runtime-check", action="store_true", help="生成独立的 16.635.1 资源和模型自检包")
    mode.add_argument("--prepare-runtime", action="store_true",
                      help="预编译自训模型 ONNX、原版 C++ 桥与端上 Android 运行时（无需底包）")
    args = parser.parse_args()
    if args.ppo and (args.runtime_check or args.models_only or args.check_env):
        parser.error("--ppo 只适用于构建训练包或预编译训练组件")

    if args.start_client:
        args.with_engine = args.launch = True
    if (args.with_engine or args.launch) and not args.runtime_check:
        parser.error("--with-engine 和 --launch 仅用于 --runtime-check")
    if (args.adb or args.serial) and not args.launch:
        parser.error("指定自检设备时请同时使用 --launch")
    if args.config:
        os.environ["FL_BUILD_CONFIG"] = str(args.config.resolve())
    catalog = None if args.probe_only else local_catalog(
        catalog=args.catalog,
        checkpoint=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256,
        deck=args.deck,
    )
    if args.models_only:
        prepare(catalog, force=args.export_models)
        return

    config = apply_overrides(load(), base_apk=args.base_apk, runtime_update=args.runtime_update)
    config["ppo"] = args.ppo
    package = PPO_PACKAGE if args.ppo else PACKAGE_NAME
    os.environ.update(
        JAVA_HOME=str(config["java_home"]),
        ANDROID_HOME=str(config["android_sdk"]),
        FL_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
    )
    os.environ["PATH"] = str(config["java_home"] / "bin") + os.pathsep + os.environ["PATH"]

    if args.check_env:
        code, _ = check_environment(config, catalog)
        raise SystemExit(code)

    BUILD.mkdir(exist_ok=True)
    profile = V15
    if config["base_apk"].is_file() or config.get("explicit_base") or not (args.probe_only or args.prepare_runtime):
        profile = PROFILES[verify_base(config["base_apk"])["libg_sha256"]]
    if args.ppo and profile != V16:
        parser.error("--ppo 必须提供已核验的 16.635.1 底包")
    if args.runtime_check:
        if profile != V16:
            raise ValueError("此自检包用于 16.635.1 底包")
        apk = build_runtime_check(config, catalog, force_models=args.export_models, offline=args.offline,
                                  with_engine=args.with_engine)
        print(f"已生成独立自检包 {apk}，不包含对战桥，不能用于离线对战。")
        if args.launch:
            from launch_check import launch
            launch(apk, adb_bin=args.adb, serial=args.serial, with_engine=args.with_engine, model=catalog.default,
                   start_client=args.start_client)
        return
    if args.probe_only:
        require_battle_bridge(profile)
        compile_probe(config, probe_path_for(profile, ppo=args.ppo), profile)
        return

    if args.prepare_runtime:
        bundle = package_update(config=config) if profile == V16 else None
        prepared = prepare_runtime_artifacts(config, catalog, force_models=args.export_models, offline=args.offline,
                                             profile=profile)
        print(json.dumps({
            "ok": True,
            "apk_version": profile.apk_version,
            "ruleset_id": profile.ruleset_id,
            "battle_bridge_supported": prepared["probe_library"] is not None,
            "resource_bundle_sha256": bundle["bundle_sha256"] if bundle else None,
            "default_model": prepared["report"]["default"],
            "models": [m["id"] for m in prepared["report"]["models"]],
            "probe_library": str(prepared["probe_library"]) if prepared["probe_library"] else None,
            "probe_sha256": prepared["probe_sha256"],
            "runtime_apk": str(prepared["runtime_apk"]),
            "runtime_apk_sha256": prepared["runtime_apk_sha256"],
        }, ensure_ascii=False, indent=2))
        return

    require_battle_bridge(profile)
    runtime_inputs(config, profile)
    ensure_tool(APKTOOL_URL, config["apktool"], APKTOOL_SHA, args.offline)

    default_name = "fl-ppo.apk" if args.ppo else DEFAULT_APK_NAME
    output = args.output.resolve() if args.output else ROOT / "dist" / default_name
    receipt = output.with_suffix(".build.json")
    if output.suffix.lower() != ".apk":
        raise ValueError("输出文件应为 .apk")
    if output.exists() or receipt.exists():
        if (args.output and not args.rebuild) or not output.is_file() or not receipt.is_file():
            raise FileExistsError(f"已有输出，请另选 --output 路径 {output}")
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        if prior.get("package") != package or prior.get("apk_sha256") != digest(output):
            raise ValueError("旧输出已被改动，请另选 --output")

    prepared = prepare_runtime_artifacts(config, catalog, force_models=args.export_models, offline=args.offline,
                                         profile=profile)
    report = prepared["report"]
    output.parent.mkdir(parents=True, exist_ok=True)
    # 补丁工具只接受 build 内的解包目录，较大的中间 APK 随输出目录存放。
    work = Path(tempfile.mkdtemp(prefix="fl-royale-apk-", dir=BUILD))
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            source, stock_meta = build_stock_offline_apk(
                config, work, prepared["runtime_apk"], prepared["probe_library"],
                archives=Path(temp),
            )
            target = Path(temp) / "signed.apk"
            sign(config, source, target)
            inspect_apk(config, target, package, report, prepared["probe_sha256"], profile)
            version = profile.content_version
            ort_service_path = output.parent / "fl-ort-x86_64.apk"
            if not args.ppo:
                build_ort_service_apk(config, report, ort_service_path, offline=args.offline)
            summary = {
                "release": "2.0-ppo" if args.ppo else "2.0-stock",
                "apk": output.name,
                "package": package,
                "launcher": "com.firstlight.offline.ResourceBootstrapActivity",
                "apk_sha256": digest(target),
                "apk_bytes": target.stat().st_size,
                "ort_service_apk": None if args.ppo else ort_service_path.name,
                "ort_service_sha256": None if args.ppo else digest(ort_service_path),
                "engine_libg_sha256": profile.libg_sha256,
                "engine_build_id": profile.build_id,
                "base_apk_sha256": stock_meta["base"]["apk_sha256"],
                "resource_bundle_sha256": stock_meta["resource_bundle_sha256"],
                "ruleset_id": profile.ruleset_id,
                "probe_sha256": prepared["probe_sha256"],
                "base_mode": stock_meta["bootstrap"],
                "content_version": version,
                **(ppo_runtime_hashes(config["base_apk"]) if args.ppo else {}),
                "default": report["default"],
                "models": report["models"],
            }
            proof = Path(temp) / "receipt.json"
            proof.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            target.replace(output)
            proof.replace(receipt)
            print(f"已签名并核验原版皇室战争离线 APK：{output}\nSHA-256 {summary['apk_sha256']}")
    finally:
        if not args.keep_build_work:
            shutil.rmtree(work)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
        raise SystemExit(f"构建失败，{exc}") from exc
