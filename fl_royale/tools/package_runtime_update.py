"""核验 ARM64 底包与对应的离线资源，生成端上安装器读取的确定性补包。"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

from audit_candidate_resources import ENGINE, MANIFEST, collect_resources, resource_path
from build_config import ROOT, load
from engine_profiles import EngineProfile, PROFILES, V15, V16

# 旧版脚本对外提供的常量保持原意。
APK_VERSION = V15.apk_version
VERSION = V15.content_version
PRISTINE_APK_SHA256 = V15.pristine_sha256
LIBG = V15.libg_sha256
FINGERPRINT = V15.fingerprint_sha256
SCDB = "assets/assets.scdb"
DEFAULT_UPDATE = ROOT / "user-provided/runtime-update"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_base(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 ARM64 单包 {path}，支持 {V15.apk_version} 和 {V16.apk_version}")
    with path.open("rb") as source:
        apk_digest = hashlib.file_digest(source, "sha256").hexdigest()
        with zipfile.ZipFile(source) as apk:
            counts = Counter(apk.namelist())
            if counts["AndroidManifest.xml"] != 1 or counts[ENGINE] != 1:
                raise ValueError(f"底包必须是包含唯一 {ENGINE} 的单包 APK")
            if any(name.startswith("assets/firstlight/") for name in counts):
                raise ValueError("拒绝将已合成的 FL Royale 客户端再次用作底包")
            probe_count = counts["lib/arm64-v8a/libcrprobe.so"]
            if probe_count > 1:
                raise ValueError("底包包含重复的 libcrprobe.so")
            with apk.open(ENGINE) as stream:
                engine_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            profile = PROFILES.get(engine_digest)
            if profile is None:
                raise ValueError(f"未知 ARM64 引擎 SHA-256 {engine_digest}，支持 15.535.13 和 16.635.1 指定构建")
            if profile == V16:
                if apk_digest != profile.pristine_sha256 or probe_count:
                    raise ValueError("16.635.1 仅支持已核验的原始 APK，整包摘要不符或已混入旧桥")
                for name, expected in ((MANIFEST, profile.fingerprint_sha256), (SCDB, profile.scdb_sha256)):
                    if counts[name] != 1:
                        raise ValueError(f"底包缺少或重复包含 {name}")
                    with apk.open(name) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise ValueError(f"16.635.1 底包内的 {name} 摘要不匹配")
    return {
        "mode": "bootstrapped" if probe_count else "pristine",
        "apk_version": profile.apk_version,
        "apk_sha256": apk_digest,
        "libg_sha256": engine_digest,
        "libg_build_id": profile.build_id,
        "pristine_exact": apk_digest == profile.pristine_sha256,
    }


def verify_resources(source: Path, profile: EngineProfile = V15) -> str:
    path = source / "fingerprint.json"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"缺少配套 {profile.content_version} 热更指纹 {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != profile.fingerprint_sha256 or (
        json.loads(data)["version"] != profile.content_version
    ):
        raise ValueError(f"热更指纹不匹配，需要 {profile.content_version}（{profile.fingerprint_sha256}）")
    db = source / "assets.scdb"
    if db.is_symlink() or (db.exists() and (not db.is_file() or sha256(db) != profile.scdb_sha256)):
        raise ValueError(f"热更 assets.scdb 与 {profile.content_version} 不匹配")
    return profile.content_version


def update_source(config: dict, profile: EngineProfile) -> Path | None:
    path = config["runtime_update"]
    if profile == V16 and not config.get("explicit_update") and (
            path is None or (path == DEFAULT_UPDATE and not path.exists())):
        return None
    if path is None:
        raise ValueError(f"未指定配套 {profile.content_version} 热更目录")
    return path


def runtime_inputs(config: dict, profile: EngineProfile, *, collect: bool = False) -> tuple[dict, dict]:
    source = update_source(config, profile)
    if source is not None:
        verify_resources(source, profile)
    report = {
        "path": str(source or config["base_apk"]),
        "source": "update_directory" if source else "embedded",
        "version": profile.content_version,
        "fingerprint_sha256": profile.fingerprint_sha256,
    }
    if profile == V15:
        return report, {}
    base = config["base_apk"]
    audit, overlay = collect_resources(base, source, profile.content_version, collect_overlay=collect)
    if (audit["arm64_engine_sha256"] != profile.libg_sha256
            or audit["fingerprint_sha256"] != profile.fingerprint_sha256):
        raise ValueError("核验资源期间底包发生变化")
    if not audit["exact_manifest_coverage"]:
        raise ValueError(f"资源缺失 {audit['missing_count']} 项 {audit['missing_examples']}，"
                         f"不匹配 {audit['mismatch_count']} 项 {audit['mismatch_examples']}")
    if collect:
        # 原生资源管理器还需要 update/assets.scdb，不能只装散文件。
        with zipfile.ZipFile(base) as apk:
            overlay["assets.scdb"] = apk.read(SCDB)
        if hashlib.sha256(overlay["assets.scdb"]).hexdigest() != profile.scdb_sha256:
            raise ValueError("打包期间资源数据库发生变化")
    report.update(resources_listed=audit["resources_listed"], resources_verified=audit["resources_verified"],
                  exact_manifest_coverage=True, scdb_sha256=profile.scdb_sha256)
    return report, overlay


def _directory_files(source: Path) -> dict[str, Path]:
    files = {}
    for path in source.rglob("*"):
        name = path.relative_to(source).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"资源路径不安全 {name}")
        if name != "fingerprint.json":
            resource_path(name)
        if path.is_file():
            files[name] = path
    return files


def _write_bundle(out: Path, files: dict[str, bytes | Path], profile: EngineProfile) -> dict:
    hashes = {}
    size = 0
    bundle = out / "runtime_update.zip"
    with zipfile.ZipFile(bundle, "x") as archive:
        for name, item in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            digest = hashlib.sha256()
            stream = item.open("rb") if isinstance(item, Path) else io.BytesIO(item)
            with stream, archive.open(info, "w") as target:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                    target.write(block)
                    size += len(block)
            hashes[name] = digest.hexdigest()
    if hashes.get("fingerprint.json") != profile.fingerprint_sha256:
        raise ValueError("打包期间资源指纹发生变化")
    if profile == V16 and hashes.get("assets.scdb") != profile.scdb_sha256:
        raise ValueError("补包缺少对应数据库")
    manifest = {
        "schema": "firstlight-runtime-update-bundle.v1",
        "runtime_content_version": profile.content_version,
        "fingerprint_sha256": hashes["fingerprint.json"],
        "file_count": len(files),
        "uncompressed_bytes": size,
        "bundle_sha256": sha256(bundle),
        "files_sha256": hashes,
    }
    data = (json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n").encode()
    if len(data) > 1024 * 1024:
        raise ValueError("资源清单超出端上安装器 1 MiB 限制")
    (out / "runtime_update.asset_manifest.json").write_bytes(data)
    return manifest


def package_update(source: Path | None = None, *, config: dict | None = None, out: Path | None = None) -> dict:
    if config is None:
        config = load()
    if source is not None:
        config = dict(config, runtime_update=source.resolve(), explicit_update=True)
    base = config["base_apk"]
    profile = PROFILES[verify_base(base)["libg_sha256"]] if base.is_file() or config.get("explicit_base") else V15
    report, files = runtime_inputs(config, profile, collect=True)
    if profile == V15:
        files = _directory_files(config["runtime_update"])
    out = out or ROOT / "build/resource-pack"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        manifest = _write_bundle(staging, files, profile)
        if profile == V16 and sha256(base) != profile.pristine_sha256:
            raise ValueError("打包期间底包发生变化")
        if report["source"] == "update_directory":
            verify_resources(config["runtime_update"], profile)
        for name in ("runtime_update.zip", "runtime_update.asset_manifest.json"):
            (staging / name).replace(out / name)
    print(f"已打包 {len(files)} 个文件，资源版本 {profile.content_version}")
    return manifest


if __name__ == "__main__":
    package_update()
