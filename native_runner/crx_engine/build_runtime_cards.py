"""按运行环境指纹重建国际服卡表，独立保存，保留原训练目录。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile

from memreader.runtime_identity import _content_hash, load_runtime_manifest
from native_runner.crx_engine import build_intl_cards as compiler


def extract_logic(pack, update, dest):
    if update is None:
        with ZipFile(pack) as archive:
            raw = archive.read("assets/fingerprint.json")
    else:
        raw = (update / "fingerprint.json").read_bytes()
    fingerprint = json.loads(raw)
    version = fingerprint["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("资源版本格式异常")
    seen = set()
    updated = 0
    with ZipFile(pack) as archive:
        for entry in fingerprint["files"]:
            key = entry["file"]
            if not key.startswith("csv_logic/"):
                continue
            if any(part in ("", ".", "..") for part in key.split("/")) or key in seen:
                raise ValueError(f"资源路径异常或重复：{key}")
            seen.add(key)
            patch = update / key if update is not None else None
            if patch is not None and patch.is_file():
                data = patch.read_bytes()
                updated += 1
            else:
                data = archive.read("assets/" + key)
            if hashlib.sha1(data).hexdigest() != entry["sha"]:
                raise ValueError(f"资源与热更清单不一致：{key}")
            path = dest / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(compiler._sc_decode(data) or data)
    if not seen:
        raise ValueError("热更清单中没有逻辑文件")
    return dict(version=version, files=len(seen), updated=updated,
                fingerprint_sha256=hashlib.sha256(raw).hexdigest())


def build(pack, update, runtime, out):
    if (update is None) != (runtime is None):
        raise ValueError("热更目录和运行指纹必须成对提供")
    identity = load_runtime_manifest(runtime) if runtime is not None else None
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, pack.open("rb") as stream:
        work = Path(tmp).resolve()
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if identity is not None and digest != identity["apk_sha256"]["split_install_time_asset_pack.apk"]:
            raise ValueError("安装资源包与运行环境不一致")
        if identity is not None and _content_hash(update, pack=pack) != identity["content_sha256"]:
            raise ValueError("热更目录与运行环境不一致")
        source = extract_logic(stream, update, work)
        source["asset_pack_sha256"] = digest
        source["scope"] = "runtime" if identity is not None else "shipped_only"
        if identity is not None and _content_hash(update, pack=pack) != identity["content_sha256"]:
            raise ValueError("重建期间热更资源发生变化")
        version = source["version"]
        root = work / f"intl_{version}_release"
        registry = root / "assets/csv_logic"
        registry.mkdir(parents=True)
        logic = root / "csv_logic"
        (work / "csv_logic").rename(logic)
        for table in [*logic.glob("spells_*_base.csv"), *logic.glob("characters_base.toml")]:
            alias = logic / (table.stem.removesuffix("_base") + table.suffix)
            if alias.exists():
                raise ValueError(f"同名卡表来源冲突：{alias.name}")
            table.rename(alias)
        # 普通模式不加载混沌模式的专属数值覆盖。
        if (logic / "chaos").is_dir():
            (logic / "chaos").rename(work / "chaos")
            source["excluded_modes"] = ["chaos"]
        compiler.fix_duplicate_tables(logic)
        shutil.copy2(logic / "global_ids_oldformat.csv", registry)
        output = work / "compiled"
        manifest = compiler.build_all(logic, work, output, release=version)
        manifest["source"] = source
        if identity is not None:
            manifest.update(runtime_sha256=identity["sha256"], engine_sha256=identity["engine_sha256"])
        for path in output.glob("*.json"):
            if path.name != "manifest.json":
                data = path.read_bytes()
                manifest["files"][path.stem] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shipped-only", action="store_true",
                        help="仅编译出厂资源用于离线核对，不生成训练环境指纹")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--update", type=Path)
    args = parser.parse_args()
    if args.shipped_only:
        if args.runtime or args.update:
            parser.error("出厂资源核对不允许混入热更目录或运行指纹")
    elif not (args.runtime and args.update):
        parser.error("运行卡表需要同时指定 --runtime 和 --update")
    build(args.pack, args.update, args.runtime, args.out)
