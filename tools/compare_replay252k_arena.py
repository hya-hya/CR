"""同种子、同权重的独立 FL16 短测对照。只读复核学习状态及逐局原生记录。"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import zstandard

from native_runner.training.replay252k import arena_runtime, volume
from native_runner.training.replay252k import duel, reinforcement as rl
from tools.verify_replay252k_progress import audit_game
from tools.verify_ppo_fl16 import require


def verify(out, report, backend):
    checks = []
    for game in report["result"]["games"]:
        a = b = duel.HOG
        if "hog_owner" in game:
            deck = tuple(game["deck"])
            a, b = (deck, duel.HOG) if game["hog_owner"] else (duel.HOG, deck)
        match = rl.MatchConfig(deck0=a, deck1=b, seed=game["seed"], location=15000000)
        checks.append(audit_game(out, game, backend, match))
    report["checks"] = checks


def inspect_sample(directory):
    timing = json.loads((directory / "timing.json").read_bytes())
    runtime = json.loads((directory / "runtime.json").read_bytes())
    arena_runtime.verify_record(runtime, "fl16-offline", runtime["sha256"])
    backend = runtime["backend"]
    require(timing["scope"] == "isolated_fl16_parallel", "只支持并行短测")
    quality = {key: timing[key] for key in ("recipe", "ppo_state_sha256", "final_state_sha256")}
    for key in ("ppo_state_sha256", "final_state_sha256"):
        require(isinstance(quality[key], str) and re.fullmatch("[0-9a-f]{64}", quality[key]), "学习状态摘要无效")
    quality["reference"] = runtime["live_reference"]
    quality["engine"] = {k: backend[k] for k in ("abi", "engine_sha256", "content_sha256", "fingerprint_sha256")}
    traces = directory.with_name(directory.name + ".arena") / "traces"
    for stage in ("ppo", "duel"):
        report = json.loads((directory / f"{stage}.json").read_bytes())
        result = report["result"]
        games = list(volume.read(directory, result.pop("journal"), f"{stage}-1.jsonl.gz"))
        require(result.pop("runtime") == runtime["sha256"], "环境指纹与报告不符")
        require(games == result["games"] and len(games) == result["matches"] == timing["games_per_stage"] > 0,
                "逐局清单与报告不符")
        result["games"] = games
        recorded = report["checks"]
        verify(directory, report, backend)
        require(recorded == list(map(list, report["checks"])), "出牌复核与报告不同")
        # 首行的路径和桥指纹随构建变化。verify 已独立核实首行配置和原始字节摘要。
        for game in games:
            native = game["native"]
            raw = zstandard.ZstdDecompressor().decompress((traces / native.pop("trace")).read_bytes())
            native.pop("trace_sha256")
            require(hashlib.sha256(raw).hexdigest() == native.pop("jsonl_sha256"), "复核后原始记录变化")
            native["body_sha256"] = hashlib.sha256(raw.partition(b"\n")[2]).hexdigest()
        quality[stage] = report
    return timing, quality


def compare(baseline, candidate):
    require(not baseline.samefile(candidate), "需要两个不同的短测目录")
    before, expected = inspect_sample(baseline)
    after, observed = inspect_sample(candidate)
    for key, value in expected.items():
        require(value == observed[key], f"短测结果不同，检查 {key}")
    return dict(scope="fl16_parallel_sample", games_per_stage=after["games_per_stage"],
                ppo_state_sha256=after["ppo_state_sha256"], final_state_sha256=after["final_state_sha256"],
                before_seconds=before["projected_seconds"], after_seconds=after["projected_seconds"],
                checks={s: list(map(sum, zip(*observed[s]["checks"], strict=True))) for s in ("ppo", "duel")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))
