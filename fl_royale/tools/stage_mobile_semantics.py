"""把本仓 FAIR 观测、动作解码及练习规则整理成安卓 Python 包。"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from engine_profiles import PROFILES, V15

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent
TARGET = ROOT / "build/mobile-semantics"
ROOT_MODULES = ("native_runner.battle_env", "native_runner.rich_synth", "native_runner.training.tracking",
                "native_runner.training.v4.tensorizer", "native_runner.training.v4.decoding",
                "native_runner.training.v4.factory")
FACTORY_EXPORTS = {"ProductionSemanticBundleV4", "production_semantic_bundle", "deck_roles_from_form_availability",
                   "_public_tracker_v4", "build_episode_tensorizer_v4"}


def mobile_module(module: str, source: str) -> tuple[str, set[str]]:
    if module == "native_runner.training.v4.training_core":
        # 仅合批训练时才用 C++ 扩展。端上沿用标准张量分支。
        return "training_ops = None\n", set()
    tree = ast.parse(source)
    if module == "native_runner.training.v4.factory":
        tree.body = [
            node for node in tree.body
            if (isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", "") != "model")
            or (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in FACTORY_EXPORTS)
        ]
        source = ast.unparse(tree) + "\n"
    deps = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            prefix = module.split(".")[:-node.level]
            for name in ([node.module] if node.module else [alias.name for alias in node.names]):
                deps.add(".".join(prefix + [name]))
        elif node.module and node.module.startswith("native_runner."):
            deps.add(node.module)
    text = source.replace("import torch\n", "import firstlight_numpy as torch\n").replace(
        "from torch import Tensor", "from firstlight_numpy import Tensor")
    return text, deps


def stage(target: Path, profile=V15) -> list[dict]:
    from local_collection import collection
    target.mkdir(parents=True, exist_ok=True)
    level, cards, towers = collection(profile.apk_version == "16.635.1")
    (target / "local_cards.py").write_text(
        f"LEVEL = {level}\nCARDS = {cards!r}\nTOWERS = {towers!r}\n", encoding="utf-8")
    pending = list(ROOT_MODULES)
    seen = set()
    manifest = []
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        relative = Path(*module.split(".")).with_suffix(".py")
        source = SOURCE / relative
        raw = source.read_text(encoding="utf-8")
        text, deps = mobile_module(module, raw)
        pending.extend(sorted(deps - seen))
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
        for directory in dest.parents:
            if directory == target:
                break
            (directory / "__init__.py").touch()
        manifest.append({"module": module, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "staged_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
    data = Path("native_runner/data")
    shutil.copytree(SOURCE / data / "competitive", target / data / "competitive")
    for name in ("native_match.json", "competitive_intl/char_table_live.json", "competitive_intl/proj_table_live.json",
                 "competitive_intl/cards_global_intl.json"):
        (target / data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / data / name, target / data / name)
    if profile.apk_version == "16.635.1":
        # 本版 arenas.csv 的 Arena_L18 是奖杯之路第 32 阶，数据表索引 144。
        # 只调整离线玩家档案，保留 AI、对战地图和锦标赛等级。
        template = target / data / "native_match.json"
        match = json.loads(template.read_text(encoding="utf-8"))
        match["battle"]["avatar0"].update(arena=54000144, scr=13500)
        template.write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
    for source in (ROOT / "on_device/python").glob("*.py"):
        shutil.copyfile(source, target / source.name)
    package = target / "fl_royale"
    package.mkdir()
    for name in ("__init__.py", "duel_policy.py", "hog26_deck.py"):
        shutil.copyfile(ROOT / name, package / name)
    (package / "runtime_profile.py").write_text(
        f'APK_VERSION = "{profile.apk_version}"\nRULESET_ID = "{profile.ruleset_id}"\n', encoding="utf-8"
    )
    (target / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=PROFILES, default=V15.libg_sha256, help="目标 ARM64 引擎摘要")
    args = parser.parse_args()
    TARGET.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        fresh = Path(tmp) / "stage"
        manifest = stage(fresh, PROFILES[args.engine])
        if TARGET.exists():
            TARGET.replace(Path(tmp) / "old")
        fresh.replace(TARGET)
    print(f"已整理 {len(manifest)} 个本仓语义模块")


if __name__ == "__main__":
    main()
