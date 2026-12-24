"""核验 FL Royale 离线训练环境，并按历史配方复核旧记录。"""

import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import zstandard

from memreader import runtime_identity as ri
from native_runner.contracts import content_hash

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "artifacts/intl-16.635.1/run-identity.json"


def baseline():
    path = Path(os.environ.get("CR_INTL_RUNTIME_MANIFEST", DEFAULT)).expanduser()
    if not path.is_file():
        raise ValueError(f"缺少实战运行基准 {path}，请用 CR_INTL_RUNTIME_MANIFEST 指定已采集的指纹")
    return ri.load_runtime_manifest(path)


def _adb(serial: str | None, *args: str, timeout=60, check=True):
    command = ["adb", *(["-s", serial] if serial else []), *args]
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
    if check and result.returncode:
        raise RuntimeError(f"ADB {args[0]} 失败，{result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def _select_serial(requested):
    lines = _adb(None, "devices").splitlines()
    devices = [parts[0] for line in lines if len(parts := line.split()) >= 2 and parts[1] == "device"]
    if requested is not None:
        if requested not in devices:
            raise RuntimeError("指定的 ADB 设备未连接或未授权")
        return requested
    if len(devices) != 1:
        raise RuntimeError("需要唯一的已授权 ADB 设备，多设备请设置 FL_TRAINING_SERIAL")
    return devices[0]


def _guest(*args):
    return subprocess.run(
        ["sudo", "-n", "waydroid", "shell", "--", *args], check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


def check_reference(reference, serial):
    """核对本机实战参考环境，不能据此宣称两个 ABI 的引擎逐拍相同。"""
    from fl_royale.tools.engine_profiles import V16
    from native_runner.training.v4.offline_backend_fl16 import RUNTIME_FINGERPRINT

    if reference["engine_sha256"] != ri.ENGINE_16_635_1_SHA256:
        raise ValueError("独立离线实验仅支持 16.635.1 实战基准")
    boot = "/proc/sys/kernel/random/boot_id"
    if _adb(serial, "shell", "cat", boot) != Path(boot).read_text().strip():
        raise ValueError("ADB 设备与本机 Waydroid 不同")
    apps = list((Path.home() / ".local/share/waydroid/data/app").glob(f"*/{ri.PACKAGE}-*"))
    if len(apps) != 1:
        raise ValueError("需要唯一的本机 Waydroid 国际服安装目录")
    app = apps[0]
    installed = ri.installed_client(app, app / "lib" / ri.ABI / "libg.so")
    pack = app / "split_install_time_asset_pack.apk"
    with ZipFile(pack) as archive:
        for name, expected in (
            ("assets/assets.scdb", V16.scdb_sha256),
            ("assets/fingerprint.json", V16.fingerprint_sha256),
        ):
            if archive.namelist().count(name) != 1:
                raise ValueError(f"国际服资源分包条目缺失或重复：{name}")
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"国际服资源分包与离线包不符：{name}")
    update = f"/data/data/{ri.PACKAGE}/update"
    if _guest("ls", "-A", update) != "fingerprint.json":
        raise ValueError("国际服热更资源与独立离线包不一致")
    paths = {f"/apex/com.android.runtime/lib64/bionic/lib{x}.so": f"lib{x}.so" for x in ("c", "m", "dl")}
    paths["/apex/com.android.runtime/bin/linker64"] = "linker64"
    paths.update({p: p for p in ("/system/build.prop", "/vendor/build.prop")})
    listing = update + "/fingerprint.json"
    hashes = {path: sha for sha, path in (line.split() for line in _guest("sha256sum", *paths, listing).splitlines())}
    if set(hashes) != set(paths) | {listing} or hashes.get(listing) != RUNTIME_FINGERPRINT:
        raise ValueError("实战资源清单与 16.635.1 运行清单不符")
    content = ri._digest(
        {
            "fingerprint.json": hashes[listing],
            "apk:assets/assets.scdb": V16.scdb_sha256,
            "apk:assets/fingerprint.json": V16.fingerprint_sha256,
        }
    )
    actual = dict(
        version=1,
        package=ri.PACKAGE,
        abi=ri.ABI,
        **installed,
        content_sha256=content,
        android_sha256={key: hashes[path] for path, key in paths.items()},
        kernel=platform.release(),
        machine=platform.machine(),
    )
    if diff := ri.runtime_differences(reference, actual):
        raise ValueError("本机与实战基准不同：" + ", ".join(diff))


def verify_record(record, mode, runtime):
    """复核时使用当轮留档，不依赖当前设备。"""
    if mode == "intl":
        if not ri.valid_runtime(record) or record["sha256"] != runtime:
            raise ValueError("国际服训练指纹与记录不一致")
        ri.require_supported_engine(record)
        return
    if mode == "fl16-offline" and record.get("mode") == "fl16-x86-benchmark":
        from .x86_arena import verify as verify_x86
        return verify_x86(record, runtime)
    from fl_royale.tools.engine_profiles import V16
    from native_runner.training.v4.offline_backend import _validated_identity
    from native_runner.training.v4.offline_backend_fl16 import PACKAGE, RUNTIME_FINGERPRINT

    data = dict(record)
    digest = data.pop("sha256", None)
    backend = data.get("backend", {})
    reference = data.get("live_reference")
    if (
        mode != "fl16-offline"
        or data.get("mode") != mode
        or data.get("exact_match") is not False
        or not ri.valid_runtime(reference)
        or reference["engine_sha256"] != ri.ENGINE_16_635_1_SHA256
        or digest != runtime
        or content_hash(data) != digest
        or backend.get("package") != PACKAGE
        or backend.get("fingerprint_sha256") != RUNTIME_FINGERPRINT
        or backend.get("abi") != "arm64-v8a"
        or backend.get("content_sha256") != V16.scdb_sha256
        or not re.fullmatch("[0-9a-f]{64}", data.get("apk_sha256", ""))
        or _validated_identity(backend) != backend
    ):
        raise ValueError("独立离线训练指纹与记录不一致")


def archive_trace(evidence, backend):
    """仅转存本局刚关闭的原始轨迹，逐字节复核后移除冗余压缩副本。"""
    source = Path(evidence["trace"])
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence["trace_sha256"]:
        raise ValueError("压缩前原生轨迹摘要不符")
    data = gzip.decompress(raw)
    start = json.loads(data[: data.index(b"\n")])
    end = json.loads(data.rstrip().rsplit(b"\n", 1)[-1])
    status = end.get("status", {})
    if (
        start["type"] != "configure"
        or start["identity"]["backend_sha256"] != backend["backend_sha256"]
        or start["seed"] != evidence["seed"]
        or start["match"]["rndSeed"] != evidence["seed"]
        or start["generation"] != evidence["generation"]
        or start["match_sha256"] != evidence["match_sha256"]
        or end["type"] != "verified"
        or status.get("finalized") is not True
        or status.get("generation") != evidence["generation"]
        or status.get("tick") != evidence["terminal_tick"]
        or status.get("worldResultRaw") != evidence["result_raw"]
        or status.get("matchSha256") != evidence["match_sha256"]
    ):
        raise ValueError("轨迹首尾、终局、建局参数或训练桥身份不符")
    target = source.with_suffix(".zst")
    packed = zstandard.ZstdCompressor(level=9, write_checksum=True).compress(data)
    with target.open("xb") as stream:
        stream.write(packed)
        stream.flush()
        os.fsync(stream.fileno())
    if zstandard.ZstdDecompressor().decompress(target.read_bytes()) != data:
        raise ValueError("轨迹无损压缩复核失败")
    source.unlink()
    return dict(
        evidence,
        trace=target.name,
        trace_sha256=hashlib.sha256(packed).hexdigest(),
        jsonl_sha256=hashlib.sha256(data).hexdigest(),
    )


def space_check(directory, games):
    # 按实测大局预留空间，运行中继续检查。保留写断点和日志的余量。
    free = shutil.disk_usage(directory).free
    estimate = games * 1024**2 + 2**30
    if free < estimate:
        raise OSError(f"轨迹卷可用 {free / 2**30:.1f} GiB，按每局 1 MiB 预计需 {estimate / 2**30:.1f} GiB")


def verify_trace(out, game):
    evidence = game.get("native", {})
    name = evidence.get("trace", "")
    if (
        evidence.get("terminal_tick") != game["ticks"]
        or evidence.get("seed") != game["seed"]
        or not re.fullmatch(str(game["seed"]) + r"-[0-9a-f]{12}\.jsonl\.(?:gz|zst)", name)
    ):
        raise ValueError("原生轨迹的种子、终局拍或文件名不符")
    path = out.with_name(out.name + ".arena") / "traces" / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != evidence.get("trace_sha256"):
            raise ValueError("原生轨迹摘要不符")


def state_digest(*modules):
    """按名称、形状、类型和原始字节核对权重与优化器，排除序列化文件元数据。"""
    import torch

    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            value = item.detach().cpu().contiguous()
            visit((str(value.dtype), tuple(value.shape)))
            digest.update(value.numpy().tobytes())
        elif isinstance(item, dict):
            visit(list(item.items()))
        elif isinstance(item, (list, tuple)):
            visit(len(item))
            for part in item:
                visit(part)
        else:
            digest.update(json.dumps(item, allow_nan=False).encode() + b"\0")

    for module in modules:
        visit(module.state_dict())
    return digest.hexdigest()
