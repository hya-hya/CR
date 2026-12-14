"""训练目录并发保护与检查点文件校验。"""

from contextlib import contextmanager
import fcntl
from pathlib import Path

import torch

from .checkpoint import CHECKPOINT_SCHEMA_V4


@contextmanager
def training_lock(directory: Path):
    """训练、恢复和选优共用同一个进程锁。"""
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"训练目录正在使用：{directory}") from error
        yield lock


def read_training_checkpoint(path: Path, *, stage: str, step: int):
    # 在 CPU 上恢复，避免随机状态被映射到 CUDA，或预检占用训练显存。
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA_V4
            or payload.get("training_stage") != stage or payload.get("update_step") != step
            or not payload.get("checkpoint_id") or not payload.get("model_state_dict")
            or not payload.get("optimizer_state_dict") or not isinstance(payload.get("extra"), dict)
            or not isinstance(payload.get("torch_rng_state"), torch.Tensor)):
        raise ValueError(f"检查点训练阶段、步数或恢复状态不匹配：{path}")
    return payload
