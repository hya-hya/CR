"""16.635.1 离线训练端的后端契约，不负责实现游戏引擎。"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import re

from fl_royale.tools.engine_profiles import V16
from memreader.runtime_identity import ENGINE_16_635_1_SHA256

from ...contracts import content_hash
from ...native_types import RunnerError

_ENGINE_HASHES = {"arm64-v8a": V16.libg_sha256, "x86_64": ENGINE_16_635_1_SHA256}
_HEX = re.compile(r"[0-9a-f]{64}")
_FACTORY = re.compile(r"([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*):([a-zA-Z_]\w*)", re.ASCII)
_REQUIRED = (
    "describe", "create_match", "step", "observe_atomic", "observe",
    "queue_hand_action_at", "queue_ability_action_at", "verify_training_result",
)


def _validated_identity(record: object) -> dict:
    if not isinstance(record, dict):
        raise RunnerError("离线后端必须返回身份字典")
    fields = (
        "protocol", "engine_version", "abi", "engine_sha256", "content_sha256",
        "backend_sha256", "offline_only", "synchronous_steps", "owners",
    )
    identity = {key: record.get(key) for key in fields}
    abi = identity["abi"]
    if (identity["protocol"] != "cr-offline-ppo-v1"
            or identity["engine_version"] != "16.635.1"
            or not isinstance(abi, str) or abi not in _ENGINE_HASHES
            or identity["engine_sha256"] != _ENGINE_HASHES[abi]):
        raise RunnerError("离线训练后端协议或 16.635.1 的引擎指纹不匹配")
    if any(not isinstance(identity[k], str) or not _HEX.fullmatch(identity[k])
           for k in ("content_sha256", "backend_sha256")):
        raise RunnerError("离线后端缺少资源或后端构建的 SHA-256")
    # 保存实测明细，便于从检查点直接追溯原生桥、客户端及展开后的资源。
    for key in ("probe_sha256", "client_sha256", "fingerprint_sha256"):
        if key in record:
            if not isinstance(record[key], str) or not _HEX.fullmatch(record[key]):
                raise RunnerError(f"离线后端 {key} 格式错误")
            identity[key] = record[key]
    for key in ("package", "service"):
        if key in record:
            if not isinstance(record[key], str) or not record[key]:
                raise RunnerError(f"离线后端 {key} 不能为空")
            identity[key] = record[key]
    owners = identity["owners"]
    if (identity["offline_only"] is not True or identity["synchronous_steps"] is not True
            or not isinstance(owners, (list, tuple))
            or any(type(o) is not int for o in owners)
            or tuple(owners) != (0, 1)):
        raise RunnerError("离线 PPO 需要只在本地运行、可按拍推进的双边对局")
    identity["owners"] = [0, 1]
    return {**identity, "sha256": content_hash(identity)}


class _PinnedOfflineBackend:
    offline_selfplay = True

    def __init__(self, native):
        for method in _REQUIRED:
            if not callable(getattr(native, method, None)):
                raise RunnerError(f"离线后端缺少方法：{method}")
        self._native = native
        self._identity = _validated_identity(native.describe())

    @property
    def identity(self):
        return {**self._identity, "owners": list(self._identity["owners"])}

    def __getattr__(self, name):
        return getattr(self._native, name)

    def _verify_identity(self, *, full=False):
        check = self._native.describe
        if not full and callable(getattr(type(self._native), "confirm_identity", None)):
            check = self._native.confirm_identity
        if _validated_identity(check()) != self._identity:
            raise RunnerError("离线训练后端身份发生变化，拒绝采集")

    def create_match(self, match):
        self._verify_identity()
        return self._native.create_match(match)

    def verify_training_result(self):
        self._verify_identity()
        result = self._native.verify_training_result()
        if result is not True:
            raise RunnerError("离线后端未确认本局训练结果")
        self._verify_identity()


@contextmanager
def open_offline_backend(spec: str):
    """只加载用户显式指定的受信任本地工厂；不搜索或下载插件。"""
    match = _FACTORY.fullmatch(spec)
    if not match:
        raise RunnerError("离线后端格式为 Python模块:工厂函数")
    module, attribute = match.groups()
    try:
        factory = getattr(importlib.import_module(module), attribute)
    except (ImportError, AttributeError) as error:
        raise RunnerError(f"无法加载本地离线后端 {spec}：{error}") from error
    if not callable(factory):
        raise RunnerError(f"离线后端工厂不可调用：{spec}")
    with factory() as native:
        yield _PinnedOfflineBackend(native)
