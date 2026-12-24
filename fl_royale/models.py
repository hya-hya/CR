"""桌面和安卓共用的本地 V4 模型清单。按清单校验本地权重。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = ROOT / "config/ai_catalog.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class LocalModel:
    id: str
    label: str
    description: str
    deck: str
    checkpoint: Path
    sha256: str
    replay_checkpoint: Path | None = None
    replay_sha256: str | None = None

    def public(self) -> dict:
        return {key: getattr(self, key) for key in ("id", "label", "description", "deck")}

    def verify(self) -> None:
        if not self.checkpoint.is_file() or self.checkpoint.suffix != ".pt":
            raise FileNotFoundError(f"找不到本地模型权重 {self.checkpoint}，可用 --checkpoint 指定")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256) or digest(self.checkpoint) != self.sha256:
            raise ValueError(f"模型权重摘要不匹配，已拒绝加载 {self.checkpoint}")

        if self.id == "hog26_tactics":
            path = self.replay_checkpoint
            if path is None or not path.is_file() or path.suffix != ".pt":
                raise FileNotFoundError(f"找不到回放模型权重 {path}")
            if digest(path) != self.replay_sha256:
                raise ValueError(f"回放模型权重摘要不匹配 {path}")

    def load(self, device: str = "cpu"):
        from native_runner.training.v4.policy_session import load_policy_v4

        self.verify()
        return load_policy_v4(self.checkpoint, device=device, expected_sha256=self.sha256, weights_only=True)


@dataclass(frozen=True)
class Catalog:
    default: str
    models: tuple[LocalModel, ...]

    def select(self, model_id: str | None = None) -> LocalModel:
        key = self.default if model_id is None else model_id
        for model in self.models:
            if model.id == key:
                return model
        raise ValueError(f"未知的本地模型 {key}")

    def public(self) -> dict:
        return {"schema": "firstlight-android-ai-catalog.v1", "default": self.default,
                "models": [item.public() for item in self.models]}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"模型清单字段重复 {key}")
        result[key] = value
    return result


def read_catalog(path: Path = DEFAULT_CATALOG) -> Catalog:
    path = path.expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or data.get("schema") != "fl-royale.local-v4.v1":
        raise ValueError("需要 fl-royale.local-v4.v1 自训模型清单")
    rows = data.get("models")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 16:
        raise ValueError("自训清单应列出 1 到 16 个模型")
    models = []
    ids = set()
    for row in rows:
        if isinstance(row, dict) and row.get("id") == "hog26_tactics":
            # 速猪只有一份训练权重，旧清单的基础模型不再参与构建。
            row = dict(row, checkpoint=row.get("replay_checkpoint"), sha256=row.get("replay_sha256"))
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in
                ("id", "label", "description", "deck", "checkpoint", "sha256")):
            raise ValueError("本地模型缺少有效的标识、名称、描述、卡组、路径或摘要")
        key = row["id"]
        if not re.fullmatch(r"[a-z0-9_]{1,48}", key) or key in ids:
            raise ValueError(f"模型标识无效或重复 {key}")
        if not row["label"].strip() or max(len(row[k].encode("utf-16-le")) for k in ("label", "description")) > 192:
            raise ValueError(f"模型 {key} 的名称或描述无效")
        if row["deck"] not in {"hog26", "mirror"} or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"模型 {key} 的卡组或摘要无效")
        replay = row.get("replay_checkpoint")
        replay_sha = row.get("replay_sha256")
        if key == "hog26_tactics" and row["deck"] != "hog26":
            raise ValueError("速猪专精必须使用 hog26 卡组")
        if key == "hog26_tactics":
            if not isinstance(replay, str) or not replay or not isinstance(replay_sha, str) or not re.fullmatch(
                r"[0-9a-f]{64}", replay_sha
            ):
                raise ValueError("回放模型需要指定回放权重和 SHA-256")
        elif replay is not None or replay_sha is not None:
            raise ValueError("只有回放模型支持附加回放权重")
        ids.add(key)
        models.append(LocalModel(key, row["label"], row["description"], row["deck"],
                                 (path.parent / Path(row["checkpoint"]).expanduser()).resolve(), row["sha256"],
                                 (path.parent / Path(replay).expanduser()).resolve() if replay else None, replay_sha))
    if data.get("default") not in ids:
        raise ValueError("默认模型未列入清单")
    return Catalog(data["default"], tuple(models))


def local_catalog(*, catalog: Path | None = None, checkpoint: Path | None = None,
                  checkpoint_sha256: str | None = None, deck: str = "hog26") -> Catalog:
    if checkpoint is None:
        if checkpoint_sha256:
            raise ValueError("--checkpoint-sha256 需要同时指定 --checkpoint")
        return read_catalog(catalog or DEFAULT_CATALOG)
    if catalog is not None or deck not in {"hog26", "mirror"}:
        raise ValueError("请单独指定 --checkpoint 或 --catalog，卡组选择 hog26 或 mirror")
    from native_runner.training.v4.policy_session import resolve_v4_checkpoint

    path = resolve_v4_checkpoint(checkpoint)
    model = LocalModel("local", "本地自训", path.stem[:48], deck, path, checkpoint_sha256 or digest(path))
    model.verify()
    return Catalog(model.id, (model,))


def add_model_arguments(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--catalog", type=Path, help="自训模型 JSON 清单")
    group.add_argument("--checkpoint", type=Path, help="本仓 V4 训练得到的 .pt 或单次训练目录")
    parser.add_argument("--checkpoint-sha256", help="指定权重预期的 SHA-256")
    parser.add_argument("--deck", choices=("hog26", "mirror"), default="hog26",
                        help="单个自训权重的默认卡组，速猪或跟随玩家")
