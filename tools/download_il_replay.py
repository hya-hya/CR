#!/usr/bin/env python3
"""完整下载 FirstLight CR 官方精选回放数据集 VanguardX101/IL_Replay。

用法:
    ./.venv/bin/python tools/download_il_replay.py DEST_DIR

下载全部 replays/*.parquet（52 片）+ actions/*.parquet（52 片）+
根目录清单文件，逐片按官方 SHA256SUMS 校验；已存在且校验通过的
文件自动跳过（断点续传）。
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESOLVE = "https://huggingface.co/datasets/VanguardX101/IL_Replay/resolve/main/"
ROOT_FILES = ("README.md", "manifest.json", "compatibility.json", "SHA256SUMS")
WORKERS = 6


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(path: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        rc = subprocess.run(
            ["curl", "-sfL", "--retry", "3", "-o", str(tmp), RESOLVE + path]
        ).returncode
        if rc == 0:
            tmp.replace(dest)
            return
        time.sleep(2 * (attempt + 1))
    raise SystemExit(f"download failed: {path}")


def fetch(entry: tuple[str, str], dest_dir: Path) -> str:
    path, want = entry
    dest = dest_dir / path
    if dest.exists() and (not want or sha256(dest) == want):
        return f"skip {path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        curl(path, dest)
        got = sha256(dest)
        if not want or got == want:
            return f"ok   {path} ({dest.stat().st_size / 1e6:.1f} MB)"
        dest.unlink()
    raise SystemExit(f"{path}: sha256 mismatch after retries")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    dest = Path(sys.argv[1]).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ROOT_FILES:
        dest_file = dest / name
        if not dest_file.exists():
            curl(name, dest_file)
    sums = {}
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        p = line.split()
        if len(p) >= 2:
            sums[p[-1].lstrip("*").lstrip("./")] = p[0].lower()
    entries = sorted(sums.items())
    print(f"{len(entries)} files to verify/download -> {dest}", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, msg in enumerate(ex.map(fetch, entries, [dest] * len(entries))):
            print(f"[{i + 1:3d}/{len(entries)}] {msg}", flush=True)
    print("DONE — all files present and sha256-verified")


if __name__ == "__main__":
    main()
