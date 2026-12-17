"""核查 Kaggle 大型对局集，独立统计 11 月终极冠军候选回放。"""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from orjson import loads
except ImportError:
    from json import loads

API = "https://api.kaggle.com/v1/datasets"
DATASET = "jackmangione/clash-royale-matchups-june2026"
REV = "90273c9116825a50c9f4bea0b643368cb77bff56"
SOURCE = "A1A2CV3/IL_Replay_1115"
ROOT = Path("artifacts/ladder16")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def request(url, **params):
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    response = session.get(url, params=params, stream=True, timeout=(20, 90))
    response.raise_for_status()
    return response


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, size, sha=None, **params):
    def valid(p):
        return p.stat().st_size == size and (sha is None or digest(p) == sha)

    if path.exists() and valid(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with request(url, **params) as response, tmp.open("wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
        if not valid(tmp):
            raise ValueError(f"文件校验失败 {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def kaggle(folder, full):
    folder.mkdir(parents=True, exist_ok=True)
    meta = request(f"{API}/view/{DATASET}").json()
    if meta["currentVersionNumber"] != 6:
        raise ValueError("上游版本变化，请重新核查文件和字段")
    save(folder / "metadata.json", meta)
    files = {}
    token = None
    while True:
        page = request(f"{API}/list/{DATASET}", pageToken=token).json()
        for entry in page["datasetFiles"]:
            name = entry["name"]
            if name in files or Path(name).name != name:
                raise ValueError(name)
            files[name] = entry["totalBytes"]
        token = page.get("nextPageToken")
        if not token:
            break
    save(folder / "files.json", files)
    if full:
        required = sum(size for name, size in files.items()
                       if not (folder / name).exists() or (folder / name).stat().st_size != size)
        if shutil.disk_usage(folder).free < required:
            raise OSError("空间不足，请用 --out 指定容量充足的目录")
    audit = {}
    for name, size in files.items():
        if name != "cardToID.json" and not name.endswith(".parquet"):
            continue
        if not full and name not in {"2026-06-23_0.parquet", "cardToID.json"}:
            continue
        path = folder / name
        download(f"{API}/download/{DATASET}/{name}", path, size, datasetVersionNumber=6)
        audit[name] = {"sha256": digest(path)}
        if name.endswith(".parquet"):
            parquet = pq.ParquetFile(path)
            times = parquet.read(columns=["time"])["time"]
            audit[name].update(rows=len(times), columns=parquet.schema.names,
                               time_range=[v.isoformat() for v in pc.min_max(times).as_py().values()])
        else:
            audit[name]["cards"] = len(json.loads(path.read_bytes()))
    save(folder / ("full.json" if full else "sample.json"), audit)


def fetch_november(folder):
    folder.mkdir(parents=True, exist_ok=True)
    files = request(f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REV}/replays").json()
    save(folder / "files.json", files)

    def fetch(item):
        path = item["path"]
        if Path(path).parent != Path("replays") or not path.endswith(".parquet"):
            raise ValueError(path)
        download(f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{path}",
                 folder / path, item["size"], item["lfs"]["oid"])

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, files))


def deck(side):
    player, = side["players"]
    cards = sorted(c["card_key"] for c in player["deck"])
    if len(set(cards)) != 8 or len(cards) != 8 or not all(cards):
        raise ValueError("卡组缺失或重复")
    return (*cards, player["tower_card"]["card_key"])


def analyze(folder, minimum):
    files = json.loads((folder / "files.json").read_bytes())
    if {i["path"] for i in files} != {f"replays/part-{i:06}.parquet" for i in range(32)}:
        raise ValueError("分片清单不完整")
    counts = defaultdict(lambda: [0, 0, 0])
    seen = set()
    sides = {}
    for item in files:
        path = folder / item["path"]
        if digest(path) != item["lfs"]["oid"]:
            raise ValueError(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                tag = row["replay_tag"]
                if not tag or tag in seen:
                    raise ValueError(tag)
                seen.add(tag)
                if row["ranked_league"] != "Ultimate Champion":
                    continue
                if (row["battle_type"], row["game_mode"]) != ("pathOfLegend", "Ranked"):
                    raise ValueError(tag)
                payload = loads(row["payload_json"])
                b = payload["battle"]
                if payload["source"]["replay_tag"] != tag or b["result"] != row["result"]:
                    raise ValueError(tag)
                a, o = deck(b["team"]), deck(b["opponent"])
                sides[tag] = (a, o)
                result = {"victory": 0, "defeat": 1, "draw": 2}[row["result"]]
                counts[a][result] += 1
                counts[o][(1, 0, 2)[result]] += 1
    if (len(seen), len(sides)) != (156160, 119539):
        raise ValueError("样本量与发布清单不符")
    ranked = sorted(counts, key=lambda d: (-counts[d][0]/sum(counts[d]), -sum(counts[d]), d))
    eligible = [d for d in ranked if sum(counts[d]) >= minimum]
    if not eligible:
        raise ValueError("没有达到最低出场次数的卡组")
    first = counts[eligible[0]]
    leaders = {d for d in eligible if counts[d][0] * sum(first) == first[0] * sum(counts[d])}
    out = folder / f"candidate-{minimum}"
    out.mkdir(exist_ok=True)
    with (out / "decks.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["eligible", "win_rate", "games", "wins", "losses", "draws",
                         *[f"card_{i}" for i in range(8)], "tower"])
        for d in ranked:
            n = sum(counts[d])
            writer.writerow([n >= minimum, counts[d][0]/n, n, *counts[d], *d])
    tags = {tag for tag, pair in sides.items() if leaders.intersection(pair)}
    exported = len(tags)
    with (out / "matches.jsonl").open("wb") as f:
        for item in files:
            p = pq.ParquetFile(folder / item["path"])
            for batch in p.iter_batches(batch_size=256, columns=["replay_tag", "payload_json"]):
                for tag, raw in zip(*batch.columns):
                    key = tag.as_py()
                    if key in tags:
                        tags.remove(key)
                        f.write(json.dumps(loads(raw.as_py()), ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    if tags:
        raise ValueError("导出不完整")
    report = dict(source=SOURCE, revision=REV, client_verified_per_match=False,
                  period_utc=["2026-11-04", "2026-11-15"], league="Ultimate Champion",
                  matches=len(sides), decks=len(ranked), minimum=minimum,
                  eligible=len(eligible), exported=exported, win_rate=first[0]/sum(first),
                  leaders=[dict(cards=d[:8], tower=d[8], wins=counts[d][0],
                                losses=counts[d][1], draws=counts[d][2]) for d in sorted(leaders)])
    save(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["kaggle", "kaggle-full", "november", "analyze"])
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--minimum", type=int, default=100)
    args = parser.parse_args()
    if args.minimum < 1:
        parser.error("最低出场次数必须为正数")
    if args.task.startswith("kaggle"):
        kaggle(args.out / "kaggle", args.task == "kaggle-full")
    else:
        if args.task == "november":
            fetch_november(args.out / "il1115")
        analyze(args.out / "il1115", args.minimum)
