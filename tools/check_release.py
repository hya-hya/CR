"""检查源码发布文件与随库数据的完整性。"""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GAME_SOURCE_DIRS = {"fl_royale", "memreader", "native_runner", "tools"}
VISUAL_MODULES = {
    "cv2", "easyocr", "imageio", "mss", "paddleocr", "pil", "pyautogui", "pyscreeze", "pytesseract", "skimage",
}
VISUAL_PACKAGES = VISUAL_MODULES | {
    "opencv-contrib-python", "opencv-contrib-python-headless", "opencv-python", "opencv-python-headless",
    "pillow", "scikit-image",
}
VISUAL_DATA_SUFFIXES = {
    ".avif", ".bmp", ".gif", ".heic", ".jpeg", ".jpg", ".m4v", ".mkv", ".mov", ".mp4", ".png",
    ".svg", ".tif", ".tiff", ".webm", ".webp",
}


def memory_only_violations(path: Path, name: str) -> list[str]:
    if path.suffix.lower() in VISUAL_DATA_SUFFIXES and name.split("/", 1)[0] in GAME_SOURCE_DIRS:
        return [f"游戏源码目录包含图像或视频：{name}"]
    if name in {"requirements.txt", "fl_royale/requirements-build.txt"}:
        failures = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            package = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
            if package:
                normalized = re.sub(r"[-_.]+", "-", package[1].lower())
                if normalized in VISUAL_PACKAGES:
                    failures.append(f"禁止引入视觉依赖：{name}:{number} ({package[1]})")
        return failures
    if path.suffix != ".py":
        return []
    try:
        source = ast.parse(path.read_bytes(), filename=name)
    except (SyntaxError, ValueError) as error:
        return [f"无法检查 Python 源码：{name} ({error})"]
    failures = []
    for node in ast.walk(source):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if module.split(".", 1)[0].lower() in VISUAL_MODULES:
                failures.append(f"禁止导入视觉模块：{name}:{node.lineno} ({module})")
    return failures


def main():
    names = set(subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode("utf-8").split("\0"))
    names.discard("")
    failures = []
    count = size = 0
    for name in sorted(names):
        path = ROOT / name
        if not path.is_file():
            continue
        count += 1
        size += path.stat().st_size
        if path.suffix.lower() in {".apk", ".so", ".scdb", ".keystore", ".jks", ".parquet", ".pt", ".safetensors"}:
            failures.append(f"源码发布包含本地产物：{name}")
        if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
            failures.append(f"源码发布包含本地配置：{name}")
        if name.startswith(("artifacts/", "native_runner/artifacts/", "checkpoints/", "runs/",
                            "build/", "builds/", "user-provided/", ".runtime/", ".audit/")):
            failures.append(f"源码发布包含本地产物目录：{name}")
        failures.extend(memory_only_violations(path, name))
    data = ROOT / "native_runner/data/competitive"
    manifest_path = data / "manifest.json"
    template = ROOT / ".env.example"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for name, entry in manifest["files"].items():
                path = data / f"{name}.json"
                if path.relative_to(ROOT).as_posix() not in names or not path.is_file():
                    path = path.with_suffix(".json.gz")
                if path.relative_to(ROOT).as_posix() not in names or not path.is_file():
                    failures.append(f"发布数据缺失：{name}")
                    continue
                with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != entry["sha256"]:
                        failures.append(f"发布数据 SHA-256 不匹配：{name}")
        except (AttributeError, EOFError, KeyError, OSError, TypeError, ValueError) as error:
            failures.append(f"无法验证发布数据：{error}")
    if template.is_file():
        for line in template.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and line.partition("=")[2].strip():
                failures.append(".env.example 的配置值必须留空")
                break
    for required in ("LICENSE", "NOTICE", "README.md",
                     manifest_path.relative_to(ROOT).as_posix(), template.name):
        if required not in names or not (ROOT / required).is_file():
            failures.append(f"发布文件缺失：{required}")
    for failure in failures:
        print(failure)
    print(f"源码发布检查完成，共 {count} 个文件、{size} 字节、{len(failures)} 项错误")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
