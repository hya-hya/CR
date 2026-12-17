"""加载 V4 训练专用的原生算子。"""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

from ..cpp_loader import load_ops


training_ops = None


def add_training_core_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--training-core", choices=("cpp", "python"), default="cpp",
        help="训练核心计算后端（默认 cpp，python 用于对照）",
    )


@cache
def cpp_ops():
    source = Path(__file__).with_suffix(".cpp")
    headers = (source.with_name("aux_training.inc"), source.with_name("lane_training.inc"))
    return load_ops(source, "cr_v4_training", headers)


def configure_training_core(backend: str) -> None:
    global training_ops
    if backend == "cpp":
        training_ops = cpp_ops()
    elif backend == "python":
        training_ops = None
    else:
        raise ValueError(f"未知训练计算后端 {backend!r}")
