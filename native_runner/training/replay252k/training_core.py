"""全卡组回放、速猪专精、PPO 和交叉博弈共享的 C++ 训练算子。"""

from functools import cache
from pathlib import Path

from ..cpp_loader import load_ops

SOURCE = Path(__file__).with_suffix(".cpp")
HEADERS = (SOURCE.with_name("replay_training.inc"),)


@cache
def ops():
    return load_ops(SOURCE, "cr_replay252k", HEADERS)
