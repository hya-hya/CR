"""按原始指纹核查 FL Royale 资源，可另存只含补充资源的压缩包。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import struct
import sys
import zipfile

ENGINE = "lib/arm64-v8a/libg.so"
MANIFEST = "assets/fingerprint.json"
SHA1 = re.compile(r"[0-9a-fA-F]{40}\Z")


def resource_path(name: str) -> PurePosixPath:
    if not isinstance(name, str) or ":" in name or "\x00" in name:
        raise ValueError(f"非法资源名 {name!r}")
    path = PurePosixPath(name)
    if (not name or name in {"fingerprint.json", "."} or path.is_absolute()
            or "\\" in name or ".." in path.parts or str(path) != name):
        raise ValueError(f"非法资源路径 {name!r}")
    return path


def read_fingerprint(data: bytes) -> tuple[str, dict[str, str]]:
    manifest = json.loads(data)
    if not isinstance(manifest, dict):
        raise ValueError("资源指纹需要 JSON 对象")
    version = manifest.get("version")
    rows = manifest.get("files")
    if not isinstance(version, str) or not version or not isinstance(rows, list) or not rows:
        raise ValueError("指纹缺少版本或资源清单")
    expected = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("资源条目需要 JSON 对象")
        name, digest = row.get("file"), row.get("sha")
        resource_path(name)
        if name in expected or not isinstance(digest, str) or not SHA1.fullmatch(digest):
            raise ValueError(f"资源重复或摘要格式异常 {name!r}")
        expected[name] = digest.lower()
    return version, expected


def fill_from_scdb(apk: zipfile.ZipFile, pending: dict[str, str]) -> dict[str, bytes]:
    if not pending or "assets/assets.scdb" not in apk.namelist():
        return {}
    by_hash: dict[str, list[str]] = {}
    for name, digest in pending.items():
        by_hash.setdefault(digest, []).append(name)
    found = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.deserialize(apk.read("assets/assets.scdb"))
        db.execute("PRAGMA query_only=ON")
        for (data,) in db.execute("SELECT data FROM asset WHERE data IS NOT NULL"):
            if not isinstance(data, bytes):
                continue
            for name in by_hash.get(hashlib.sha1(data).hexdigest(), ()):
                found[name] = data
    return found


def fill_from_split(xapk: Path, pending: dict[str, str]) -> dict[str, bytes]:
    if not pending:
        return {}
    with zipfile.ZipFile(xapk) as outer:
        name = "install_time_asset_pack.apk"
        info = outer.getinfo(name)
        if info.file_size > 1024**3 or outer.namelist().count(name) != 1:
            raise ValueError("XAPK 资源包过大或重复")
        archive = io.BytesIO(outer.read(info))
    found = {}
    with zipfile.ZipFile(archive) as split:
        names = Counter(split.namelist())
        for name, expected in pending.items():
            member = f"assets/{name}"
            if names[member] != 1:
                continue
            data = split.read(member)
            if hashlib.sha1(data).hexdigest() == expected:
                found[name] = data
    return found


def collect_resources(base: Path, update: Path | None, expected_version: str,
                      xapk: Path | None = None, *, collect_overlay: bool = False) -> tuple[dict, dict[str, bytes]]:
    """逐项校验资源，只收集 APK 未直接提供的部分，避免复制造成内存峰值。"""
    verified = Counter()
    missing, mismatched = [], []
    overlay: dict[str, bytes] = {}
    if update is not None:
        update = update.resolve(strict=True)
        if not update.is_dir():
            raise ValueError("资源路径必须是目录")
    with zipfile.ZipFile(base) as apk:
        names = Counter(apk.namelist())
        for required in (ENGINE, MANIFEST, "AndroidManifest.xml"):
            if names[required] != 1:
                raise ValueError(f"APK 应包含且仅包含一个 {required}")
        if names["assets/assets.scdb"] > 1:
            raise ValueError("APK 内含多个资源数据库")
        with apk.open(ENGINE) as stream:
            header = stream.read(20)
            if len(header) != 20 or header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != 183:
                raise ValueError("libg.so 必须为小端 AArch64 ELF")
        with apk.open(ENGINE) as stream:
            engine_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        raw = apk.read(MANIFEST)
        version, expected = read_fingerprint(raw)
        if version != expected_version:
            raise ValueError(f"底包指纹版本 {version} 与预期 {expected_version} 不符")
        if update is not None and (update / "fingerprint.json").is_symlink():
            raise ValueError("热更指纹不能使用符号链接")
        if update is not None and (update / "fingerprint.json").is_file():
            external_version, external_expected = read_fingerprint((update / "fingerprint.json").read_bytes())
            if external_version != version or external_expected != expected:
                raise ValueError("热更与底包的指纹不匹配")
        for name, expected_sha in expected.items():
            member = f"assets/{name}"
            if names[member] > 1:
                raise ValueError(f"APK 条目重复 {member}")
            target = update.joinpath(*resource_path(name).parts) if update is not None else None
            if target is not None and (target.is_symlink() or target.exists()):
                if not target.is_file() or target.resolve(strict=True) != target:
                    raise ValueError(f"热更条目不是目录内的普通文件 {name}")
                with target.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha1").hexdigest()
                source = "update_directory"
            elif names[member]:
                with apk.open(member) as stream:
                    actual = hashlib.file_digest(stream, "sha1").hexdigest()
                source = "apk"
            else:
                missing.append(name)
                continue
            if actual == expected_sha:
                verified[source] += 1
                if collect_overlay and source == "update_directory":
                    data = target.read_bytes()
                    if hashlib.sha1(data).hexdigest() != expected_sha:
                        raise ValueError(f"检查期间热更文件发生变化 {name}")
                    if not names[member]:
                        overlay[name] = data
                    else:
                        with apk.open(member) as original:
                            if hashlib.file_digest(original, "sha1").hexdigest() != expected_sha:
                                overlay[name] = data
            else:
                mismatched.append(name)
        recovered = fill_from_scdb(apk, {name: expected[name] for name in missing})
        verified["apk_scdb"] = len(recovered)
        overlay.update(recovered)
    missing = [name for name in missing if name not in overlay]
    # 此版本的原始指纹列出了空占位文件，APK 的打包工具会省略它。
    # 只允许这个精确路径和空字节串的已知摘要，不推断任何其他缺项。
    placeholder = "pushnotifications/.gitkeep"
    if (version == "16.635.1" and placeholder in missing
            and expected[placeholder] == hashlib.sha1(b"").hexdigest() and xapk is None):
        overlay[placeholder] = b""
        verified["empty_placeholder"] = 1
        missing.remove(placeholder)
    if xapk is not None:
        recovered = fill_from_split(xapk, {name: expected[name] for name in missing})
        verified["local_xapk"] = len(recovered)
        overlay.update(recovered)
        missing = [name for name in missing if name not in recovered]
    if collect_overlay:
        overlay["fingerprint.json"] = raw
    return {
        "fingerprint_version": version,
        "fingerprint_sha256": hashlib.sha256(raw).hexdigest(),
        "arm64_engine_sha256": engine_sha,
        "resources_listed": len(expected),
        "resources_verified": {key: verified[key] for key in ("apk", "update_directory", "apk_scdb", "local_xapk", "empty_placeholder")},
        "missing_count": len(missing),
        "missing_by_category": dict(Counter(n.split("/")[0] for n in missing).most_common()),
        "missing_examples": missing[:12],
        "mismatch_count": len(mismatched),
        "mismatch_examples": mismatched[:12],
        "exact_manifest_coverage": not missing and not mismatched,
        "engine_bridge_compatibility": "not_verified",
        "resource_overlay_zip": None,
    }, overlay


def audit(base: Path, update: Path | None, expected_version: str,
          xapk: Path | None = None, overlay_zip: Path | None = None) -> dict:
    report, overlay = collect_resources(base, update, expected_version, xapk,
                                        collect_overlay=overlay_zip is not None)
    if overlay_zip is not None and report["exact_manifest_coverage"]:
        with zipfile.ZipFile(overlay_zip, "x") as out:
            for name, data in sorted(overlay.items()):
                out.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        report["resource_overlay_zip"] = str(overlay_zip)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apk", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--update", type=Path, help="候选资源目录，只读")
    parser.add_argument("--xapk", type=Path, help="可选的本地 XAPK 资源包，仅接受摘要一致的资源")
    parser.add_argument("--overlay-zip", type=Path, help="另存底包缺少的文件，请使用新路径")
    args = parser.parse_args()
    try:
        result = audit(args.apk, args.update, args.version, args.xapk, args.overlay_zip)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, sqlite3.Error) as exc:
        print(f"资源校验失败，{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["exact_manifest_coverage"] else 1


if __name__ == "__main__":
    sys.exit(main())
