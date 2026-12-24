"""FL Royale 原版皇室战争离线对战管理入口（构建、拉取底包、安装至 Waydroid 或安卓设备并启动原版大厅）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .models import ROOT, add_model_arguments, digest, local_catalog

TOOLS = ROOT / "tools"
DEFAULT_APK = ROOT / "dist/fl-royale.apk"
APP_RELEASE_CATALOG = ROOT / "build/android-release-catalog.json"
PACKAGE = "com.firstlight.offline"
LAUNCHER = "com.firstlight.offline/com.firstlight.offline.ResourceBootstrapActivity"


def _load_tools():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import build as build_mod
    import build_config
    import package_runtime_update
    import pull_device_inputs

    return build_mod, build_config, package_runtime_update, pull_device_inputs


def _resolve_install_adb(explicit: str | None, serial: str | None) -> list[str]:
    if explicit:
        cmd = [explicit]
    elif env_adb := os.environ.get("CR_ADB"):
        cmd = [env_adb]
    else:
        waydroid_bridge = ROOT.parent / "tools/waydroid_adb.py"
        if waydroid_bridge.is_file() and (serial in (None, "waydroid")):
            return [sys.executable, str(waydroid_bridge)]
        _, build_config, _, _ = _load_tools()
        cfg = build_config.load()
        sdk_adb = build_config.resolve_tool(cfg["android_sdk"] / "platform-tools", "adb", ".exe")
        if sdk_adb.is_file():
            cmd = [str(sdk_adb)]
        elif found := shutil.which("adb"):
            cmd = [found]
        else:
            raise FileNotFoundError("未找到可用的 adb 或 tools/waydroid_adb.py")
    if serial and serial != "waydroid":
        cmd.extend(("-s", serial))
    return cmd


def _invoke_build_cli(*extra_args: str) -> None:
    result = subprocess.run([sys.executable, "-B", str(TOOLS / "build.py"), *extra_args])
    if result.returncode:
        raise SystemExit(result.returncode)


def _forward_model_args(args: argparse.Namespace) -> list[str]:
    forwarded: list[str] = []
    if getattr(args, "catalog", None):
        forwarded.extend(("--catalog", str(args.catalog)))
    if getattr(args, "checkpoint", None):
        forwarded.extend(("--checkpoint", str(args.checkpoint)))
        if getattr(args, "deck", None):
            forwarded.extend(("--deck", args.deck))
    if getattr(args, "checkpoint_sha256", None):
        forwarded.extend(("--checkpoint-sha256", args.checkpoint_sha256))
    if getattr(args, "config", None):
        forwarded.extend(("--config", str(args.config)))
    if getattr(args, "base_apk", None):
        forwarded.extend(("--base-apk", str(args.base_apk)))
    if getattr(args, "runtime_update", None):
        forwarded.extend(("--runtime-update", str(args.runtime_update)))
    if getattr(args, "offline", False):
        forwarded.append("--offline")
    if getattr(args, "export_models", False):
        forwarded.append("--export-models")
    return forwarded


def _verify_signed_apk(apk_path: Path) -> dict:
    receipt_path = apk_path.with_suffix(".build.json")
    if not apk_path.is_file():
        raise FileNotFoundError(f"找不到已构建的原版离线 APK：{apk_path}")
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("package") != PACKAGE or receipt.get("apk_sha256") != digest(apk_path):
            raise ValueError(f"APK 与构建回执不一致，请重新执行 build：{apk_path}")
        build_mod, *_ = _load_tools()
        profile = build_mod.PROFILES.get(receipt.get("engine_libg_sha256"))
        if profile is None or receipt.get("content_version") != profile.content_version:
            raise ValueError("回执中缺少匹配的引擎和资源版本，请重新构建")
        build_mod.require_battle_bridge(profile)
        if (receipt.get("engine_build_id", profile.build_id) != profile.build_id
                or receipt.get("ruleset_id", profile.ruleset_id) != profile.ruleset_id):
            raise ValueError("回执中的引擎构建标识或规则版本不一致")
        return receipt
    raise ValueError(f"缺少构建回执，无法确认 APK 的引擎版本，请重新构建：{receipt_path}")


def _install_and_launch(apk_path: Path, *, adb_bin: str | None, serial: str | None, no_launch: bool) -> None:
    receipt = _verify_signed_apk(apk_path)
    adb = _resolve_install_adb(adb_bin, serial)
    # Waydroid 包装脚本只接受 install <文件>，SDK adb 支持 -r。
    options = [] if Path(adb[-1]).name == "waydroid_adb.py" else ["-r"]
    ort_service = apk_path.parent / "fl-ort-x86_64.apk"
    if receipt.get("ort_service_apk") and ort_service.is_file():
        abis = subprocess.run(
            [*adb, "shell", "getprop", "ro.product.cpu.abilist64"],
            capture_output=True, text=True, check=False,
        ).stdout
        if "x86_64" in abis:
            print(f"[FL Royale] 检测到 x86_64 转译环境，正在安装同签名推理服务 ({ort_service.name})...", flush=True)
            subprocess.run([*adb, "install", *options, str(ort_service)], check=True)
    print(f"[FL Royale] 正在安装原版离线 APK ({apk_path.name}, SHA-256={receipt['apk_sha256'][:16]}...)...", flush=True)
    subprocess.run([*adb, "install", *options, str(apk_path)], check=True)
    if not no_launch:
        print(f"[FL Royale] 正在启动皇室战争原版离线大厅 ({LAUNCHER})...", flush=True)
        subprocess.run([*adb, "shell", "am", "start", "-W", "-n", LAUNCHER], check=True)
        print("[FL Royale] 已发送启动请求，离线大厅状态以引擎日志为准。")
    else:
        print("[FL Royale] 已完成安装，未请求启动。")


def _print_missing_inputs_guide(status: dict) -> None:
    for key, label in (("base_apk", "底包"), ("runtime_update", "资源")):
        entry = status["game_inputs"][key]
        if not entry["ok"]:
            print(f"{label}校验失败：{entry['error']}", file=sys.stderr)
    print("可用 --base-apk 指定 ARM64 单包。16.635.1 自动核验内置资源，"
          "15.535.13 需用 --runtime-update 指定 15.535.86 热更。", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    for name, help_text in (
        ("run", "构建（若尚未生成）、安装并在 Waydroid 或安卓设备上启动原版皇室战争离线客户端"),
        ("check", "核查编译工具链、本地模型权重、底包、资源与原生桥版本"),
        ("prepare", "预编译自训模型与端上运行时，16.635.1 同步打包资源，15 版编译原生桥"),
        ("compat", "生成 16.635.1 资源与推理自检包，可选验证 ARM64 引擎装载"),
        ("build", "打包并签名原版皇室战争离线 APK (dist/fl-royale.apk)"),
    ):
        p = sub.add_parser(name, help=help_text)
        add_model_arguments(p)
        p.add_argument("--config", type=Path, help="构建配置文件路径")
        p.add_argument("--base-apk", type=Path, help="指定 15.535.13 或 16.635.1 ARM64 单包")
        p.add_argument("--runtime-update", type=Path, help="指定配套热更目录，16.635.1 默认读取包内资源")
        p.add_argument("--offline", action="store_true", help="仅使用本机缓存离线构建")
        p.add_argument("--export-models", action="store_true", help="强制重新导出自训 V4 模型")
        if name == "compat":
            p.add_argument("--with-engine", action="store_true", help="加入本机原始 ARM64 引擎，测试标准库加载，不包含对战桥")
            p.add_argument("--launch", action="store_true", help="安装并启动自检，等待本次进程的六步推理回执")
            p.add_argument("--start-client", action="store_true", help="含 --with-engine --launch，检查通过后启动原始 GameApp，未接入离线对战")
            p.add_argument("--adb", help="指定 SDK adb 的路径")
            p.add_argument("--serial", help="指定目标设备序列号，默认使用唯一连接的设备")
        if name in ("build", "run"):
            p.add_argument("--output", type=Path, default=DEFAULT_APK, help="原版离线 APK 路径（默认 fl_royale/dist/fl-royale.apk）")
        if name == "run":
            p.add_argument("--rebuild", action="store_true", help="强制重新构建 APK 后再安装启动")
            p.add_argument("--adb", help="指定安装使用的 adb 路径")
            p.add_argument("--serial", help="指定目标 Android 设备序列号（默认优先本机 Waydroid）")
            p.add_argument("--no-launch", action="store_true", help="仅安装 APK，不自动拉起游戏窗口")

    p_pull = sub.add_parser("pull", help="从已连接的 Android 设备/模拟器拉取底包及对应资源")
    p_pull.add_argument("--adb", help="指定 adb 可执行文件路径")
    p_pull.add_argument("--serial", help="指定设备序列号（如 127.0.0.1:16384）")
    p_pull.add_argument("--package", default="nullsroyale.rel.free", help="设备上的底包包名")
    p_pull.add_argument("--apk-out", type=Path, help="底包输出路径")
    p_pull.add_argument("--update-out", type=Path, help="热更输出目录")
    p_pull.add_argument("--skip-apk", action="store_true", help="仅拉取热更目录")
    p_pull.add_argument("--skip-update", action="store_true", help="仅拉取底包 APK")

    return parser


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    known_subcommands = {"run", "check", "prepare", "build", "compat", "pull", "-h", "--help"}
    if not raw or raw[0] not in known_subcommands:
        raw = ["run", *raw]
    parser = build_parser()
    args = parser.parse_args(raw)
    # 发布权重独立于训练的固定起点；显式构建参数仍然优先。
    if args.command != "pull" and args.catalog is None and args.checkpoint is None and APP_RELEASE_CATALOG.is_file():
        args.catalog = APP_RELEASE_CATALOG
    build_mod, build_config, _, pull_mod = _load_tools()

    if args.command == "pull":
        result = pull_mod.pull_all(
            adb_bin=args.adb,
            serial=args.serial,
            package=args.package,
            apk_out=args.apk_out,
            update_out=args.update_out,
            skip_apk=args.skip_apk,
            skip_update=args.skip_update,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "check":
        if args.config:
            os.environ["FL_BUILD_CONFIG"] = str(args.config.resolve())
        catalog = local_catalog(
            catalog=args.catalog,
            checkpoint=args.checkpoint,
            checkpoint_sha256=args.checkpoint_sha256,
            deck=args.deck,
        )
        cfg = build_mod.apply_overrides(build_config.load(), base_apk=args.base_apk, runtime_update=args.runtime_update)
        code, _ = build_mod.check_environment(cfg, catalog)
        raise SystemExit(code)

    if args.command == "compat":
        flags = ["--with-engine"] if args.with_engine else []
        if args.launch:
            flags.append("--launch")
        if args.start_client:
            flags.append("--start-client")
        if args.adb:
            flags.extend(("--adb", args.adb))
        if args.serial:
            flags.extend(("--serial", args.serial))
        _invoke_build_cli("--runtime-check", *flags, *_forward_model_args(args))
        return

    if args.command == "prepare":
        _invoke_build_cli("--prepare-runtime", *_forward_model_args(args))
        return

    if args.command == "build":
        extra = [*_forward_model_args(args)]
        if args.output != DEFAULT_APK:
            extra.extend(("--output", str(args.output)))
        _invoke_build_cli(*extra)
        return

    # 即使 dist 中已有成品，也必须先比对本次指定的底包，禁止跨版安装。
    apk_path = args.output.expanduser().resolve()
    if args.config:
        os.environ["FL_BUILD_CONFIG"] = str(args.config.resolve())
    cfg = build_mod.apply_overrides(build_config.load(), base_apk=args.base_apk, runtime_update=args.runtime_update)
    if args.rebuild or not apk_path.is_file():
        catalog = local_catalog(
            catalog=args.catalog,
            checkpoint=args.checkpoint,
            checkpoint_sha256=args.checkpoint_sha256,
            deck=args.deck,
        )
        _, status = build_mod.check_environment(cfg, catalog, emit_json=False)
        if not status["game_inputs_ready"]:
            _print_missing_inputs_guide(status)
            raise SystemExit(1)
        if not status["native_bridge"]["ok"]:
            raise ValueError(status["native_bridge"]["error"])
        extra = [*_forward_model_args(args)]
        if apk_path != DEFAULT_APK.resolve():
            extra.extend(("--output", str(apk_path)))
        if args.rebuild:
            extra.append("--rebuild")
        _invoke_build_cli(*extra)
    elif cfg["base_apk"].is_file() or cfg.get("explicit_base"):
        info = build_mod.verify_base(cfg["base_apk"])
        profile = build_mod.PROFILES[info["libg_sha256"]]
        build_mod.require_battle_bridge(profile)
        receipt = _verify_signed_apk(apk_path)
        if (receipt.get("engine_libg_sha256") != profile.libg_sha256
                or receipt.get("content_version") != profile.content_version):
            raise ValueError("现有 APK 与指定引擎或资源版本不相符，请用 --rebuild 重新生成")

    _install_and_launch(apk_path, adb_bin=args.adb, serial=args.serial, no_launch=args.no_launch)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"FL Royale 运行失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
