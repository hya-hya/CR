#!/usr/bin/env python3
"""hog IL cache 收尾：从 shard manifest 收 train-tags + 缺失侧补跑清单。

用法：
  python tools/hog_il_tags.py --cache artifacts/K/cache \
      --scan artifacts/K/scan --tags-out /tmp/train_tags.txt \
      --missing-out /tmp/missing_tags.txt
"""
import argparse
import json
import struct
from pathlib import Path


def _manifest_tags(zst_path: Path) -> list[str]:
    import zstandard
    raw = zst_path.read_bytes()
    data = zstandard.ZstdDecompressor().decompress(
        raw, max_output_size=200 * 1024 * 1024)
    mlen = struct.unpack_from("<Q", data, 8)[0]
    man = json.loads(data[16:16 + mlen])
    return [s["replay_tag"] for s in man.get("sequences", [])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--scan", type=Path, required=True,
                    help="scan 目录（含全部应产侧）")
    ap.add_argument("--tags-out", type=Path, required=True)
    ap.add_argument("--missing-out", type=Path, required=True)
    args = ap.parse_args()

    produced: set[str] = set()
    for zst in sorted(args.cache.glob("hog-shard-*.cril.zst")):
        produced.update(_manifest_tags(zst))
    args.tags_out.write_text("\n".join(sorted(produced)) + "\n")
    print(f"train-tags: {len(produced)} 侧 → {args.tags_out}")

    # 应产全集 = scan 目录侧清单（与 produce 的筛选同口径文件）
    want: set[str] = set()
    for f in sorted(args.scan.glob("*.json")) + sorted(
            args.scan.glob("*.jsonl")):
        try:
            for line in f.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tag = row.get("replay_tag") or row.get("tag")
                if tag:
                    want.add(str(tag))
        except Exception:
            continue
    missing = sorted(want - produced)
    args.missing_out.write_text("\n".join(missing) + ("\n" if missing else ""))
    print(f"应产={len(want)} 已产={len(produced)} 缺失={len(missing)}"
          f" → {args.missing_out}")


if __name__ == "__main__":
    main()
