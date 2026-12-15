"""将底包、引擎、热更和对战桥按构建配对，版本号不作为信任依据。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class EngineProfile:
    apk_version: str
    content_version: str
    pristine_sha256: str
    libg_sha256: str
    build_id: str
    fingerprint_sha256: str
    scdb_sha256: str

    @property
    def ruleset_id(self) -> str:
        key = f"firstlight-local-v1:{self.libg_sha256}:{self.fingerprint_sha256}"
        return hashlib.sha256(key.encode("ascii")).hexdigest()


V15 = EngineProfile(
    "15.535.13", "15.535.86",
    "685c115ee432d5fd2d7be856a58ea0cb029c9c187aa9061f3cd250994dfbcf2a",
    "110aa2b5cac391c498645e072b0d88729428c2c2845e7e2737ca8ee979059783",
    "90e6f351f0dec4a28b494c3812d2629fd45d5a83",
    "e0cb2fb9eb2fdd0df1afcb00df3e3ba61cf25aa8b24e39c17cc391d952a4e339",
    "4b99bfd5d5fb52fe79bba74cd1990ce08fc4f46064d905c64cb5c281b6474e7b",
)
V16 = EngineProfile(
    "16.635.1", "16.635.1",
    "4b66312e271596a66ca0c434f40c73f9ed377a7aa89a6f983a6ea675216194f2",
    "0b580222e5a3502cf153bb5e6297ec32d2b154b605b777c74873dd75722e4eaa",
    "179ac4bd38c205bc5041d372a79f1c2f929b1c30",
    "9388c75dd0495b8080738d6f41f1ab307dc727a8dd5e8b8f8a420a48c09dd50b",
    "ef0fd2bd4246805e93b3861155874f405796ac81fa45ade89c9c25a9844fed1e",
)
PROFILES = {p.libg_sha256: p for p in (V15, V16)}


def require_battle_bridge(profile: EngineProfile) -> None:
    # 编译出的桥包含特定版本的函数入口、结构布局和资源校验，不能跨版使用。
    if profile not in (V15, V16):
        raise ValueError(
            f"{profile.apk_version} ARM64 引擎（Build ID {profile.build_id}）缺少匹配的离线对战桥。"
            f"当前仅支持 {V15.apk_version} 与 {V16.apk_version}。"
        )
