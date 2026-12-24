"""使用本仓 V4 模型生成可校验的端上推理包和模型选择器。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from fl_royale.models import Catalog, add_model_arguments, digest, local_catalog

BUILD = ROOT / "build"
ASSETS = BUILD / "android-assets/firstlight"
JAVA = BUILD / "generated-java/com/firstlight/offline/PolicyModelCatalog.java"
FILES = ("policy.onnx", "schema.json", "binding.json")


def source_identity() -> str:
    h = hashlib.sha256()
    for name in ("torch", "onnx", "onnxruntime", "onnxscript", "numpy"):
        h.update(f"{name}={importlib.metadata.version(name)}\n".encode())
    runner = ROOT.parent / "native_runner"
    sources = [Path(__file__), ROOT / "models.py", runner / "data/competitive/manifest.json",
               ROOT / "duel_policy.py", *runner.glob("*.py"),
               *(ROOT / "on_device/python").glob("*.py"),
               *(runner / "training").glob("*.py"), *(runner / "training/v4").glob("*.py"),
               *(ROOT / "research/mobile_inference").glob("*.py")]
    for path in sorted(sources):
        h.update(f"{path.relative_to(ROOT.parent).as_posix()} {digest(path)}\n".encode())
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def java_catalog(default, entries):
    cases = []
    for item in entries:
        if item["id"] == "hog26_tactics":
            continue
        cases.append(f'            case "{item["id"]}": return new OnDeviceOrtPolicy.ModelSpec('
                     f'"{item["asset"]}", "{item["sha256"]}", "{item["schema_asset"]}", '
                     f'"{item["binding_asset"]}", {item["state_width"]});')
    return '''package com.firstlight.offline;

// 由 tools/export_models.py 按本次校验成功的自训模型生成。
public final class PolicyModelCatalog {
    public static final String DEFAULT_ID = "DEFAULT_MODEL";
    private PolicyModelCatalog() {}
    public static OnDeviceOrtPolicy.ModelSpec forId(String id) {
        if (id == null) throw new IllegalArgumentException("缺少模型标识");
        switch (id) {
CASES
            default: throw new IllegalArgumentException("未知的本地模型 " + id);
        }
    }
}
'''.replace("DEFAULT_MODEL", default).replace("CASES", "\n".join(cases))


def reusable(item, model, fingerprint):
    if item.get("source_identity") != fingerprint or item.get("checkpoint_sha256") != model.sha256:
        return False
    directory = ASSETS / "models" / model.id
    return all((directory / name).is_file() and digest(directory / name) == item.get("files", {}).get(name)
               for name in FILES) and item["files"]["policy.onnx"] == item.get("sha256")


def export_replay(model, directory):
    import torch
    from native_runner.training.replay252k.export import write_mobile_weights

    path = model.replay_checkpoint
    if path is None or digest(path) != model.replay_sha256:
        raise ValueError("回放模型摘要不匹配")
    state = torch.load(path, map_location="cpu", weights_only=True)
    write_mobile_weights(state, directory / "replay.npz", tactics=True)
    return model.replay_sha256


def prepare(catalog: Catalog, *, force=False):
    from fl_royale.research.mobile_inference.export_catalog_onnx import export
    import torch

    torch.set_num_threads(2)
    for model in catalog.models:
        model.verify()
    fingerprint = source_identity()
    manifest = BUILD / "android_model_catalog.json"
    prior = {}
    if not force and manifest.is_file():
        try:
            prior = {item["id"]: item for item in json.loads(manifest.read_text(encoding="utf-8"))["models"]}
        except (KeyError, ValueError, TypeError):
            pass
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp) / "firstlight"
        entries = []
        for model in catalog.models:
            directory = stage / "models" / model.id
            directory.mkdir(parents=True)
            if model.id == "hog26_tactics":
                sha = export_replay(model, directory)
                asset = directory / "replay.npz"
                entries.append(dict(id=model.id, checkpoint_sha256=sha, replay_checkpoint_sha256=sha,
                                    asset=f"firstlight/models/{model.id}/replay.npz", sha256=digest(asset),
                                    bytes=asset.stat().st_size, files={"replay.npz": digest(asset)},
                                    source_identity=fingerprint))
                continue
            old = prior.get(model.id, {})
            if reusable(old, model, fingerprint):
                for name in FILES:
                    shutil.copyfile(ASSETS / "models" / model.id / name, directory / name)
                result = old
            else:
                print(f"正在导出自训模型 {model.label}", flush=True)
                result = export(model, directory)
            prefix = f"firstlight/models/{model.id}"
            result.update(source_identity=fingerprint, asset=f"{prefix}/policy.onnx", schema_asset=f"{prefix}/schema.json",
                          binding_asset=f"{prefix}/binding.json", files={name: digest(directory / name) for name in FILES})
            entries.append(result)
            print(f'{model.id} · 训练步 {result["update_step"]} · 循环宽度 {result["state_width"]} · {result["sha256"]}')
        public = catalog.public()
        for item, row in zip(public["models"], entries, strict=True):
            if "replay_checkpoint_sha256" in row:
                item.update(replay_sha256=row["replay_checkpoint_sha256"], replay_asset_sha256=row["files"]["replay.npz"])
            item.update(sha256=row["checkpoint_sha256"])
            if "update_step" in row:
                item["step"] = row["update_step"]
        write_json(stage / "ai_catalog.json", public)
        report = {"schema": "fl-royale.local-ort.v2", "input_count": 93, "output_count": 8,
                  "default": catalog.default, "models": entries}
        if all(row["id"] == "hog26_tactics" for row in entries):
            report.update(input_count=0, output_count=0)
        write_json(Path(temp) / manifest.name, report)
        (Path(temp) / JAVA.name).write_text(java_catalog(catalog.default, entries), encoding="utf-8")
        ASSETS.parent.mkdir(parents=True, exist_ok=True)
        JAVA.parent.mkdir(parents=True, exist_ok=True)
        if ASSETS.exists():
            ASSETS.replace(Path(temp) / "old")
        stage.replace(ASSETS)
        (Path(temp) / JAVA.name).replace(JAVA)
        (Path(temp) / manifest.name).replace(manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="忽略已有导出结果")
    add_model_arguments(parser)
    args = vars(parser.parse_args())
    force = args.pop("force")
    prepare(local_catalog(**args), force=force)


if __name__ == "__main__":
    main()
