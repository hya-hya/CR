"""独立复核同顺序、同阶段的两次本地满批基准。只核对离线记录，不判定实战一致性。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch
import zstandard

from native_runner.contracts import content_hash
from native_runner.training.replay252k.train import digest
from native_runner.training.v4.offline_backend import _validated_identity
from tools.benchmark_fl_skills import summary
from tools.train_fl_skills import WIDTH


def read(root, step):
    path = root / f"bench-{step:03}.json"
    report = json.loads(path.read_bytes())
    runtime = json.loads((root / "runtime.json").read_bytes())
    signature = runtime.pop("sha256")
    if (report["scope"] != "independent_benchmark" or report["step"] != step
            or signature != report["runtime"] or signature != content_hash(runtime)
            or len(report["games"]) != WIDTH or runtime["exact_match"] is not False
            or digest(path.with_suffix(".pt")) != report["sha256"]):
        raise ValueError(f"基准身份、数量或权重摘要错误，{path}")
    trained = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    return report["games"], runtime, trained


def trace(root, game, runtime):
    evidence = game["native"]
    name = evidence["trace"]
    if name != Path(name).name:
        raise ValueError("归档名称不能包含路径")
    path = root.with_name(root.name + ".arena") / "traces" / name
    packed = path.read_bytes()
    if sha256(packed).hexdigest() != evidence["trace_sha256"]:
        raise ValueError(f"压缩记录摘要错误，{path}")
    raw = zstandard.ZstdDecompressor().decompress(packed)
    if sha256(raw).hexdigest() != evidence["jsonl_sha256"]:
        raise ValueError(f"原始记录摘要错误，{path}")
    index = raw.index(b"\n")
    header = json.loads(raw[:index])
    if (Path(header.pop("trace")).resolve() != path.resolve() or header["type"] != "configure"
            or any(header[key] != evidence[key] for key in ("seed", "generation", "match_sha256"))
            or _validated_identity(header.pop("identity")) != runtime["backend"]):
        raise ValueError(f"建局记录与运行环境或对局不符，{path}")
    return header, raw[index + 1:]


def max_difference(a, b):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return max((max_difference(v, b[k]) for k, v in a.items()), default=0.)
    if isinstance(a, (tuple, list)) and isinstance(b, type(a)):
        return max((max_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape or not a.isfinite().all() or not b.isfinite().all():
            raise ValueError("权重或优化器张量类型、形状或有限性错误")
        return (a.double() - b.double()).abs().max().item() if a.numel() else 0.
    if isinstance(a, (str, int, float, bool, type(None))) and type(a) is type(b) and a == b:
        return 0.
    raise ValueError("权重或优化器的结构、配置不同")


def audit(source, baseline, candidate, step, *, compare_abi=False):
    a, am, at = read(baseline, step)
    b, bm, bt = read(candidate, step)
    keys = ("engine_sha256", "content_sha256", "fingerprint_sha256", "abi", "client_sha256")
    if compare_abi:
        from native_runner.training.replay252k import arena_runtime, x86_arena

        ah, bh = content_hash(am), content_hash(bm)
        arena_runtime.verify_record(dict(am, sha256=ah), "fl16-offline", ah)
        x86_arena.verify(dict(bm, sha256=bh), bh)
        keys = ("engine_version", "content_sha256", "fingerprint_sha256")
    if am["live_reference"] != bm["live_reference"] or any(am["backend"][k] != bm["backend"][k] for k in keys):
        raise ValueError("两次基准的引擎、资源或参考环境不同")
    original = json.loads((source / f"stage-{step:03}.json").read_bytes())["games"]

    def pair(args):
        x, y, z = args
        h1, body1 = trace(baseline, x, am)
        h2, body2 = trace(candidate, y, bm)
        return summary(x) != summary(z), summary(y) != summary(z), h1 != h2, body1 != body2, len(body1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        totals = list(map(sum, zip(*pool.map(pair, zip(a, b, original, strict=True)), strict=True)))
    if at.keys() != bt.keys():
        raise ValueError("两次基准保存的更新字段不同")
    return dict(candidate=candidate.name, step=step, worlds=len(a), baseline_summary_differences=totals[0],
                candidate_summary_differences=totals[1], configuration_differences=totals[2],
                body_differences=totals[3], body_bytes=totals[4],
                max_absolute_difference={k: max_difference(at[k], bt[k]) for k in at})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "baseline", "candidate"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stages", nargs="+", type=int, default=[13, 14])
    parser.add_argument("--compare-abi", action="store_true", help="限定 ARM64 基准与本机 x86_64 独立实验对照")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for step in args.stages:
        row = audit(args.source, args.baseline, args.candidate, step, compare_abi=args.compare_abi)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if any(value for key, value in row.items() if key.endswith("_differences")):
            raise SystemExit("对局、建局配置或轨迹正文有差异")
