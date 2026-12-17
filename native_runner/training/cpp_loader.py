"""按源码和 PyTorch ABI 编译、加锁发布原生训练算子。"""

from functools import cache
import hashlib
import importlib.util
import sysconfig
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch


@cache
def load_ops(source: Path, namespace: str, dependencies: tuple[Path, ...] = ()):
    library = _build(source, namespace, dependencies, python=False)
    torch.ops.load_library(str(library))
    return getattr(torch.ops, namespace)


@cache
def load_python(source: Path, namespace: str, dependencies: tuple[Path, ...] = ()):
    """使用 PyTorch 随附的 pybind11 头文件构建宿主采集器。"""
    library = _build(source, namespace, dependencies, python=True)
    spec = importlib.util.spec_from_file_location(namespace, library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(source, namespace, dependencies, *, python):
    import fcntl
    from torch.utils.cpp_extension import get_default_build_root

    torch_root = Path(torch.__file__).resolve().parent
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    abi = int(torch.compiled_with_cxx11_abi())
    lib_dir = torch_root / "lib"
    flags = [
        "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{torch_root / 'include'}", str(source),
    ]
    if python:
        flags.extend([f"-I{sysconfig.get_path('include')}", "-fvisibility=hidden"])
    else:
        flags.extend([f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-ltorch_cpu", "-lc10"])
    digest = hashlib.sha256(source.read_bytes())
    for path in dependencies:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(repr((torch.__version__, torch.version.git_version, compiler, flags)).encode())
    build_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    build_dir = build_root / namespace / digest.hexdigest()[:24]
    library = build_dir / "training_core.so"

    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        with (build_dir / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not library.is_file():
                with tempfile.TemporaryDirectory(dir=build_dir) as temp_dir:
                    output = Path(temp_dir) / library.name
                    subprocess.run([*compiler, *flags, "-o", str(output)], check=True)
                    output.replace(library)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"无法编译或加载 C++ 训练核心 {namespace}，请检查 CXX 和 PyTorch 环境") from error
    return library
