"""加载 V4 训练专用的原生算子。"""

from __future__ import annotations

import argparse
from functools import cache
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch


training_ops = None


def add_training_core_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--training-core", choices=("cpp", "python"), default="cpp",
        help="训练核心计算后端（默认 cpp，python 用于对照）",
    )


@cache
def _load_cpp_ops():
    import fcntl
    from torch.utils.cpp_extension import get_default_build_root

    source = Path(__file__).with_suffix(".cpp")
    torch_root = Path(torch.__file__).resolve().parent
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    abi = int(torch.compiled_with_cxx11_abi())
    lib_dir = torch_root / "lib"
    flags = [
        "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{torch_root / 'include'}", str(source), f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-ltorch_cpu", "-lc10",
    ]
    digest = hashlib.sha256(source.read_bytes())
    digest.update(repr((torch.__version__, torch.version.git_version, compiler, flags)).encode())
    build_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    build_dir = build_root / "cr_v4_training" / digest.hexdigest()[:24]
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
        torch.ops.load_library(str(library))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise RuntimeError("无法编译或加载 C++ 训练核心。可用 --training-core python 切换后端。") from error
    return torch.ops.cr_v4_training


def configure_training_core(backend: str) -> None:
    global training_ops
    if backend == "cpp":
        training_ops = _load_cpp_ops()
    elif backend == "python":
        training_ops = None
    else:
        raise ValueError(f"未知训练计算后端 {backend!r}")
