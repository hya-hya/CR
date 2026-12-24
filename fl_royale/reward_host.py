"""加载师生奖励对局使用的宿主 C++ 传输算子。"""

from functools import cache
from pathlib import Path

from native_runner.training.cpp_loader import load_python


@cache
def ops():
    return load_python(Path(__file__).with_suffix(".cpp"), "cr_fl_reward_host")
