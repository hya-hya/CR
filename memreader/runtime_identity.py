"""从本机文件和进程映射核对国际服客户端运行环境。"""

from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath
import platform
import stat
from zipfile import BadZipFile, ZipFile

from memreader.evidence_json import read_evidence

PACKAGE = "com.supercell.clashroyale"
ABI = "x86_64"
# 训练场和采集器的原生布局绑定仓库已核对的 16.635 构建。安装更新不能自动更新布局。
SUPPORTED_ENGINE_SHA256 = "03669ed7d50c81627262ed846f3d45e85a5a02c480219979a64d48c7fb3a2a77"
_RUNTIME_LIBS = frozenset({"linker64", "libc.so", "libdl.so", "libm.so"})
_BUILD_PROPS = ("/system/build.prop", "/vendor/build.prop")


def require_supported_engine(identity: dict) -> None:
    if identity.get("engine_sha256") != SUPPORTED_ENGINE_SHA256:
        raise ValueError(f"当前引擎与 16.635 采集器和训练场布局不兼容，未经核验的引擎摘要：{identity.get('engine_sha256')}")


def _stamp(info: os.stat_result) -> tuple:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=8192)
def _file_hash(path: Path, identity: tuple) -> str:
    with path.open("rb") as source:
        if _stamp(os.fstat(source.fileno())) != identity:
            raise ValueError(f"文件在读取前改变：{path.name}")
        digest = file_digest(source, "sha256").hexdigest()
        if _stamp(os.fstat(source.fileno())) != identity:
            raise ValueError(f"文件在读取期间改变：{path.name}")
    return digest


def _hash(path: Path) -> str:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"运行环境文件无效：{path.name}")
    return _file_hash(path, _stamp(info))


@lru_cache(maxsize=16)
def _package_engine_hash(apk: Path, identity: tuple) -> str:
    with apk.open("rb") as source:
        if _stamp(os.fstat(source.fileno())) != identity:
            raise ValueError("架构分包在读取前改变")
        with ZipFile(source) as package, package.open(f"lib/{ABI}/libg.so") as engine:
            digest = file_digest(engine, "sha256").hexdigest()
        if _stamp(os.fstat(source.fileno())) != identity:
            raise ValueError("架构分包在读取期间改变")
    return digest


def installed_client(app_dir: Path, engine: Path) -> dict:
    """核对安装树里的引擎和 APK 内同 ABI 引擎，读取分包摘要。"""
    def snapshot():
        result = {}
        for path in app_dir.iterdir():
            if path.suffix == ".apk":
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"安装分包文件无效：{path.name}")
                result[path.name] = _stamp(info)
        return result

    apks = snapshot()
    arch_name = f"split_config.{ABI}.apk"
    if not {"base.apk", arch_name, "split_install_time_asset_pack.apk"} <= apks.keys():
        raise ValueError("客户端缺少主 APK、架构分包或初始资源分包")
    engine_hash = _hash(engine)
    if _package_engine_hash(app_dir / arch_name, apks[arch_name]) != engine_hash:
        raise ValueError("加载的 libg.so 与架构分包里的引擎不同")
    hashes = {name: _file_hash(app_dir / name, stamp) for name, stamp in sorted(apks.items())}
    if snapshot() != apks or _hash(engine) != engine_hash:
        raise ValueError("读取指纹期间客户端安装文件发生变化")
    return {"engine_sha256": engine_hash, "apk_sha256": hashes}


def _content_snapshot(root: Path) -> dict[Path, tuple]:
    if root.is_symlink():
        raise ValueError("热更目录不能是符号链接")
    if not (root / "assets.scdb").is_file():
        raise ValueError("找不到实际客户端的热更资源库 assets.scdb")

    def fail(error):
        raise error

    files = {}
    for directory, dirs, names in os.walk(root, onerror=fail):
        current = Path(directory)
        for name in dirs + names:
            if (current / name).is_symlink():
                raise ValueError(f"热更资源包含未绑定的链接：{name}")
        for name in names:
            path = current / name
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"热更资源文件无效：{name}")
            if name.endswith(("-wal", "-journal")) and info.st_size:
                raise ValueError("热更资源尚有未合并的事务")
            files[path] = _stamp(info)
    return files


def _content_hash(root: Path) -> str:
    snapshot = _content_snapshot(root)
    files = {path.relative_to(root).as_posix(): _file_hash(path, stamp) for path, stamp in snapshot.items()}
    if snapshot != _content_snapshot(root):
        raise ValueError("读取指纹期间热更资源发生变化")
    return _digest(files)


def _digest(value: dict) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _mapped_file(root: Path, label: str, entries: set[tuple]) -> tuple[PurePosixPath, Path]:
    identities = {entry[:3] for entry in entries}
    if len(identities) != 1:
        raise ValueError(f"没有唯一可核对的运行时映射：{label}")
    raw_path, device, inode = identities.pop()
    guest = PurePosixPath(raw_path)
    path = root.joinpath(*guest.parts[1:])
    info = path.stat()
    major, minor = (int(value, 16) for value in device.split(":"))
    if (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino) != (major, minor, inode):
        # Waydroid 的只读 APEX 可能经 OverlayFS 映射。maps 报挂载设备号，
        # stat 报底层设备号，逐段核对内核 map_files 指向的实际文件。
        same = (label in _RUNTIME_LIBS and guest.parts[:3] == ("/", "apex", "com.android.runtime")
                and info.st_ino == inode and all(
                    os.path.samestat(info, (root.parent / "map_files" / segment).stat())
                    for _, _, _, segment in entries))
        if not same:
            raise ValueError(f"运行时映射与当前安装文件的身份不同：{label}")
    return guest, path


def process_runtime(pid: int, *, proc: Path = Path("/proc")) -> dict:
    """核对指定本机进程实际映射的客户端和 Android 运行库。"""
    proc_pid = proc / str(pid)
    root = proc_pid / "root"
    if (proc_pid / "cmdline").read_bytes().split(b"\0", 1)[0] != PACKAGE.encode():
        raise ValueError("目标进程不是国际服客户端主进程")
    mappings = {name: set() for name in _RUNTIME_LIBS | {"libg.so"}}
    mapped_apks = {}
    for line in (proc_pid / "maps").read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not parts[5].startswith("/"):
            continue
        path = parts[5]
        label = PurePosixPath(path.removesuffix(" (deleted)")).name
        if label.endswith(".apk") and PurePosixPath(path).parent.name.startswith(PACKAGE + "-"):
            if path.endswith(" (deleted)"):
                raise ValueError(f"进程仍引用已被替换的分包：{label}")
            mapped_apks.setdefault(label, set()).add((path, parts[3], int(parts[4]), parts[0]))
        if label in mappings:
            if path.endswith(" (deleted)"):
                raise ValueError(f"进程仍引用已被替换的文件：{label}")
            mappings[label].add((path, parts[3], int(parts[4]), parts[0]))
    guest_engine, engine = _mapped_file(root, "libg.so", mappings.pop("libg.so"))
    if (guest_engine.parts[:3] != ("/", "data", "app") or guest_engine.parts[-3:] != ("lib", ABI, "libg.so")
            or not guest_engine.parents[2].name.startswith(PACKAGE + "-")):
        raise ValueError("libg.so 不在预期的国际服 x86_64 安装树")
    for label, entries in mapped_apks.items():
        guest, _ = _mapped_file(root, label, entries)
        if guest.parent != guest_engine.parents[2]:
            raise ValueError(f"进程加载的分包与引擎来自不同安装目录：{label}")
    client = installed_client(engine.parents[2], engine)
    android = {
        label: _hash(_mapped_file(root, label, entries)[1]) for label, entries in sorted(mappings.items())
    }
    android.update({name: _hash(root / name.lstrip("/")) for name in _BUILD_PROPS})
    identity = {
        "version": 1, "package": PACKAGE, "abi": ABI, **client,
        "content_sha256": _content_hash(root / "data" / "data" / PACKAGE / "update"),
        "android_sha256": android, "kernel": platform.release(), "machine": platform.machine(),
    }
    return {**identity, "sha256": _digest(identity)}


def valid_runtime(value: object) -> bool:
    if not isinstance(value, dict):
        return False

    def is_hash(digest):
        return isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)

    apks, android = value.get("apk_sha256"), value.get("android_sha256")
    return (
        type(value.get("version")) is int and value["version"] == 1 and value.get("package") == PACKAGE
        and value.get("abi") == ABI and is_hash(value.get("engine_sha256")) and is_hash(value.get("content_sha256"))
        and isinstance(apks, dict) and {"base.apk", f"split_config.{ABI}.apk", "split_install_time_asset_pack.apk"} <= apks.keys()
        and isinstance(android, dict) and (_RUNTIME_LIBS | set(_BUILD_PROPS)) == android.keys()
        and all(is_hash(digest) for digest in (*apks.values(), *android.values()))
        and all(isinstance(value.get(field), str) and value[field] for field in ("kernel", "machine"))
        and value.get("sha256") == _digest({name: item for name, item in value.items() if name != "sha256"})
    )


def runtime_differences(expected: dict, actual: dict) -> list[str]:
    return sorted(name for name in expected.keys() | actual.keys() if name != "sha256" and expected.get(name) != actual.get(name))


def load_runtime_manifest(path: Path) -> dict:
    value = read_evidence(path)
    if not valid_runtime(value):
        raise ValueError(f"客户端运行环境指纹无效：{path}")
    return value


def runtime_event(session: str, stage: str, *, identity: dict | None = None,
                  world: str | None = None, error: str | None = None) -> dict:
    return {"type": "replay_runtime", "session": session, "stage": stage,
            "world": world, "identity": identity, "error": error}


def inspect_runtime(pid: int, session: str, stage: str, *, world: str | None = None) -> dict:
    try:
        identity = process_runtime(pid)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        return runtime_event(session, stage, world=world, error=str(error))
    return runtime_event(session, stage, identity=identity, world=world)


def recorded_runtime(path: Path, world: str | None = None) -> dict:
    """只提取实战环境基准，不给对局判定回放通过。"""
    from tools.verify_battle_replay import load_capture

    capture = load_capture(path, world=world)
    if not capture.header or capture.header["source"] != "live" or not capture.world:
        raise ValueError("需要有原始采集标记的实战存档")
    before, after = capture.runtime_before, capture.runtime_after
    if not valid_runtime(before) or not valid_runtime(after):
        raise ValueError("实战存档缺少有效的开局前或终局后环境指纹")
    if changes := runtime_differences(before, after):
        raise ValueError(f"实战期间环境发生变化：{', '.join(changes)}")
    return before


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="读取运行中的国际服客户端环境指纹")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pid", type=int, help="本机 Waydroid 游戏主进程 PID")
    source.add_argument("--check-install", type=Path, help="仅核对安装目录的分包和引擎兼容性，不生成环境指纹")
    source.add_argument("--from-capture", type=Path, help="从实战原始 JSONL 提取前后一致的环境指纹")
    parser.add_argument("--world", help="选择实战存档中的单局 world")
    parser.add_argument("--out", type=Path, help="新建指纹文件，拒绝覆盖已有基准")
    args = parser.parse_args(argv)
    try:
        if args.check_install is not None:
            if args.world is not None or args.out is not None:
                parser.error("--check-install 不生成运行时指纹，不能与 --world 或 --out 同用")
            app = args.check_install
            client = installed_client(app, app / "lib" / ABI / "libg.so")
            supported = client["engine_sha256"] == SUPPORTED_ENGINE_SHA256
            print(json.dumps({"scope": "installation_only", **client, "supported_engine": supported,
                              "expected_engine_sha256": SUPPORTED_ENGINE_SHA256}, indent=2))
            return 0 if supported else 1
        if args.from_capture is not None:
            identity = recorded_runtime(args.from_capture, args.world)
        else:
            if args.pid <= 0 or args.world is not None:
                parser.error("PID 必须为正整数，--world 仅适用于 --from-capture")
            identity = process_runtime(args.pid)
        output = json.dumps(identity, ensure_ascii=False, indent=2)
        if args.out:
            with args.out.open("x", encoding="utf-8") as destination:
                print(output, file=destination)
        else:
            print(output)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
