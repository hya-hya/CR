"""仅供本机独立满批基准。使用同版 x86_64 客户端库，单独记录 ABI 与构建摘要。"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from fl_royale.tools.engine_profiles import V16
from native_runner.contracts import content_hash
from native_runner.crx_engine.build_intl_cards import _sc_decode
from native_runner.training.v4 import offline_backend_fl16 as fl
from native_runner.training.v4.offline_backend import _PinnedOfflineBackend, _validated_identity
from . import arena_runtime as ar

MODE = "fl16-x86-benchmark"
SERVICE = "fl16-local-batch"
ROOT = Path.home() / ".local/share/waydroid"
SOURCES = Path(__file__).with_name("x86_64")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(directory):
    return {str(p.relative_to(directory)): digest(p) for p in directory.rglob("*") if p.is_file()}


def unpack(pack, out):
    # 只需逻辑表、地图和离线建局依赖。分包整体已与实战基准核对。
    with ZipFile(pack) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.startswith("assets/"):
                continue
            name = entry.filename[7:]
            if not (name.startswith(("csv_logic/", "tilemaps/", "legacy_vfx/"))
                    or (name.startswith("csv_client/") and name.count("/") == 1
                        and name != "csv_client/billing_packages_china.csv")
                    or name in ("data_manifest.toml", "assets.scdb", "locations/training_arena.csv",
                                "locations/ronintemple_arena.csv")):
                continue
            if ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError("资源路径无效")
            raw = archive.read(entry)
            data = raw if name == "assets.scdb" else _sc_decode(raw)
            if not data:
                raise ValueError(f"资源解码失败 {name}")
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)


def build(out):
    sdk = Path(os.environ.get("ANDROID_SDK_ROOT", Path.home() / "Android/Sdk"))
    ndk = Path(os.environ.get("ANDROID_NDK_HOME", sdk / "ndk/27.3.13750724"))
    compiler = ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android33-clang++"
    platform = sdk / "platforms/android-34/android.jar"
    include = ar.ROOT / "fl_royale/baseline/native_runner/probe"
    subprocess.run([compiler, "-std=c++17", "-I", include, "-fPIC", "-shared", "-static-libstdc++",
                    *(["-DFL_BATCH_PROFILE=1"] if os.environ.get("FL_BATCH_PROFILE") == "1" else []),
                    "-O3", "-Wall", "-Wextra", SOURCES / "arena.cpp", "-ldl", "-llog", "-landroid",
                    "-o", out / "arena.so"], check=True, timeout=120)
    subprocess.run(["javac", "--release", "8", "-cp", platform, "-d", out.parent, SOURCES / "Arena.java"],
                   check=True, timeout=60)
    subprocess.run([sdk / "build-tools/36.1.0/d8", "--min-api", "31", "--lib", platform,
                    "--output", out / "arena.jar", out.parent / "Arena.class"], check=True, timeout=60)


def verify(record, runtime):
    data = dict(record)
    signature = data.pop("sha256", None)
    backend = data["backend"]
    reference = data["live_reference"]
    proof = data["build"]
    if (set(proof) != {"arena.so", "arena.jar", "manifest", "client"}
            or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in proof.values())
            or signature != runtime or content_hash(data) != runtime or data["mode"] != MODE
            or data["exact_match"] is not False or not ar.ri.valid_runtime(reference)
            or backend != _validated_identity(backend) or backend["abi"] != "x86_64"
            or reference["engine_sha256"] != backend["engine_sha256"]
            or backend["content_sha256"] != V16.scdb_sha256
            or backend["fingerprint_sha256"] != fl.RUNTIME_FINGERPRINT
            or backend["service"] != SERVICE or backend["backend_sha256"] != content_hash(data["build"])
            or backend["probe_sha256"] != data["build"]["arena.so"]
            or backend["client_sha256"] != data["build"]["client"]):
        raise ValueError("独立 x86_64 满批基准身份无效")


class LocalBatch(fl._Fl16OfflineBackend):
    """复用原有带长度检查的批次协议。只在当前进程的本地连接上执行。"""

    def __init__(self, conn, identity, check):
        self._conn = conn
        self._reader = conn.makefile("rb")
        self._generation = 0
        self._record = None
        self._identity = identity
        self._check = check

    def describe(self):
        self._check()
        return self.confirm_identity()

    def confirm_identity(self):
        if self._conn is None:
            raise RuntimeError("独立基准连接已关闭")
        return dict(self._identity)

    def create_match(self, match):
        raise RuntimeError("奖励训练只支持本机 1024 局并发批次")


@contextmanager
def session(serial, app, directory, files):
    remote = "/data/local/tmp/flx-" + secrets.token_hex(12)
    staged = ROOT / remote[1:]
    base = "/" + str(app.relative_to(ROOT))
    arch = base + "/lib/x86_64"
    args = [f"CR_HOST_UID={os.getuid()}", f"CR_ARCH={arch}", f"CLASSPATH={remote}/arena.jar",
            f"LD_LIBRARY_PATH={arch}", "app_process", f"-Djava.library.path={arch}", "/system/bin", "Arena", base]
    command = f"cd {remote} && exec " + shlex.join(["env", *args])

    def check():
        if (manifest(staged) != files or digest(app / "lib/x86_64/libg.so") != ar.ri.ENGINE_16_635_1_SHA256
                or ar._adb(serial, "shell", "sha256sum", arch + "/libg.so").split()[0] != ar.ri.ENGINE_16_635_1_SHA256):
            raise ValueError("独立引擎、资源或运行文件变化")

    ar._adb(serial, "shell", "mkdir", "-m", "700", remote)
    try:
        ar._adb(serial, "push", str(directory) + "/.", remote + "/")
        ar._adb(serial, "shell", f"chmod -R a-w,go+rX {remote} && chmod 555 {remote}/arena.so && chmod 755 {remote}")
        check()
        with subprocess.Popen(["adb", "-s", serial, "shell", command], stdout=subprocess.PIPE) as proc:
            try:
                if not select.select([proc.stdout], [], [], 60)[0] or proc.stdout.readline() != b"READY\n":
                    raise RuntimeError(f"独立资源或执行框架初始化失败，退出码 {proc.poll()}")
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                    conn.settimeout(60)
                    # 使用目录描述符避免长用户名超过 Unix 套接字的路径上限。
                    folder = os.open(staged, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
                    try:
                        conn.connect(f"/proc/self/fd/{folder}/batch.sock")
                    finally:
                        os.close(folder)
                    _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                    if uid != staged.stat().st_uid or uid != 2000:
                        raise ValueError("训练进程身份错误")
                    yield conn, check
                if proc.wait(timeout=15):
                    raise RuntimeError("独立训练进程退出异常")
            finally:
                if proc.poll() is None:
                    proc.terminate()
    finally:
        ar._adb(serial, "shell", f"chmod -R u+w {remote} && rm -r {remote}")


@contextmanager
def independent(_workdir, reference):
    serial = ar._select_serial(os.environ.get("FL_TRAINING_SERIAL") or None)
    ar.check_reference(reference, serial)
    app, = (ROOT / "data/app").glob(f"*/{ar.ri.PACKAGE}-*")
    with TemporaryDirectory(prefix="fl-native-") as temp:
        out = Path(temp) / "runtime"
        out.mkdir()
        build(out)
        unpack(app / "split_install_time_asset_pack.apk", out)
        files = manifest(out)
        from . import batch_games
        sources = [Path(__file__), Path(fl.__file__), Path(batch_games.__file__),
                   Path(__file__).with_name("batch_actor.py"), Path(__file__).with_name("batch_returns.py"),
                   Path(__file__).with_name("batch_field.py"), *batch_games.SOURCES]
        client = content_hash({p.name: digest(p) for p in sources})
        proof = {"arena.so": files["arena.so"], "arena.jar": files["arena.jar"],
                 "manifest": content_hash(files), "client": client}
        identity = dict(protocol="cr-offline-ppo-v1", abi="x86_64", engine_version="16.635.1",
                        engine_sha256=ar.ri.ENGINE_16_635_1_SHA256, content_sha256=V16.scdb_sha256,
                        probe_sha256=files["arena.so"], backend_sha256=content_hash(proof),
                        fingerprint_sha256=fl.RUNTIME_FINGERPRINT, client_sha256=client, service=SERVICE,
                        offline_only=True, synchronous_steps=True, owners=[0, 1], batch_v=1, wait_windows=1,
                        batch_capacity=1024, skill_v=1, delta_v=1, skill_delta_v=1)
        with session(serial, app, out, files) as (conn, check):
            backend = LocalBatch(conn, identity, check)
            try:
                native = _PinnedOfflineBackend(backend)
                record = dict(mode=MODE, live_reference=reference, backend=native.identity, build=proof, exact_match=False)
                record["sha256"] = content_hash(record)
                verify(record, record["sha256"])

                def recheck():
                    ar.check_reference(reference, serial)
                    native._verify_identity(full=True)

                yield native, record, recheck
            finally:
                backend._disconnect()
