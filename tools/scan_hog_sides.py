# -*- coding: utf-8 -*-
"""scan_hog_sides.py —— 从 IL_Replay 252238 场中筛 2.6 速猪专家侧。

复用 build_hog_expert_manifest.select_sides 的原始判据（未改一处）：
- 8 卡精确牌组 = cannon-ev1/skeletons-ev1/musketeer-hero/hog-rider/
  ice-golem/ice-spirit/fireball/the-log；塔兵=tower-princess。
- 结果=胜利，或败局但终局塔血相对差 <=5%（close_loss，weight 0.25）。
- 该侧至少一次 hog-rider 出牌。
- side->owner 映射按 data_i 真侧（与 royaleapi_replay 一致）。

用法：
  ./.venv/bin/python tools/scan_hog_sides.py \
      --root /data/IL_Replay --out artifacts/K/scan --workers 16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import orjson
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from native_runner.tools.experiments.build_hog_expert_manifest import (  # noqa: E402
    select_sides,
)


def scan_one(part_path: str, out_dir: str) -> dict:
    part = Path(part_path)
    name = part.stem  # part-000000
    rows_out = Path(out_dir) / f"{name}.jsonl"
    n_rows = 0
    n_sides = 0
    stats = {"part": name, "rows": 0, "selected_sides": 0,
             "wins": 0, "close_losses": 0, "errors": 0}
    with rows_out.open("w", encoding="utf-8") as fh:
        pf = pq.ParquetFile(part)
        for batch in pf.iter_batches(batch_size=256,
                                     columns=["replay_tag", "payload_json"]):
            tags = batch.column(0).to_pylist()
            payloads = batch.column(1).to_pylist()
            for tag, raw in zip(tags, payloads, strict=True):
                n_rows += 1
                try:
                    payload = orjson.loads(raw)
                    rows = select_sides(payload, tag)
                except Exception:
                    stats["errors"] += 1
                    continue
                for row in rows:
                    row["part"] = name
                    fh.write(json.dumps(row, sort_keys=True,
                                        ensure_ascii=False) + "\n")
                    n_sides += 1
                    if row["outcome"] == "win":
                        stats["wins"] += 1
                    else:
                        stats["close_losses"] += 1
    stats["rows"] = n_rows
    stats["selected_sides"] = n_sides
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    parts = sorted((args.root / "replays").glob("part-*.parquet"))
    if not parts:
        raise SystemExit(f"no parquet under {args.root / 'replays'}")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(scan_one, str(p), str(args.out)): p
                for p in parts}
        done = 0
        for fut in as_completed(futs):
            st = fut.result()
            stats.append(st)
            done += 1
            print(json.dumps(
                {"event": "part_done", "part": st["part"],
                 "rows": st["rows"], "selected_sides": st["selected_sides"],
                 "done_parts": done, "total_parts": len(parts),
                 "elapsed_s": round(time.time() - t0, 1)},
                sort_keys=True), flush=True)
    summary = {
        "schema": "K-hog-scan.v1",
        "dataset_root": str(args.root),
        "parts": len(parts),
        "replays": sum(s["rows"] for s in stats),
        "selected_sides": sum(s["selected_sides"] for s in stats),
        "wins": sum(s["wins"] for s in stats),
        "close_losses": sum(s["close_losses"] for s in stats),
        "errors": sum(s["errors"] for s in stats),
        "per_part": sorted(stats, key=lambda s: s["part"]),
        "seconds": round(time.time() - t0, 1),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"event": "scan_complete", **{
        k: summary[k] for k in ("replays", "selected_sides", "wins",
                                "close_losses", "errors", "seconds")}},
        sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
