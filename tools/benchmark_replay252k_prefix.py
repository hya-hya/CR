"""在已提交的首批四局上复测 PPO。只读内存归档，模型副本不落盘。"""

import argparse
import gzip
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import zstandard

from native_runner.training.replay252k import reinforcement as rl
from native_runner.training.replay252k.model import Policy
from native_runner.training.v4.offline_backend import _PinnedOfflineBackend
from native_runner.training.v4.offline_backend_fl16 import _Fl16OfflineBackend
from native_runner.training.v4.ppo_runtime import build_ppo_environment_v4, ppo_environment_config_v4
from tools.verify_ppo_fl16 import require
from tools.verify_replay252k_progress import audit


class Archive(_Fl16OfflineBackend):
    """以原始响应驱动同一采集代码，命令与归档有差异立即停止。"""

    def __init__(self, path, tmp):
        super().__init__("127.0.0.1", 26790, 45, records=tmp)
        with zstandard.open(path, "rt") as stream:
            data = [json.loads(line) for line in stream]
        self.status_record = data[-1]["status"]
        self.rows = iter(data)
        self.header = next(self.rows)

    def _request(self, command):
        op, *args = command.split()
        if op in ("describe", "confirm"):
            return self.header["identity"]
        if op == "configure":
            require(json.loads(command.partition(" ")[2]) == self.header["match"], "配置不同")
        elif op == "close":
            return {"generation": self._generation}
        elif op == "status":
            return self.status_record
        row = next(self.rows)
        if op == "action":
            require(row["type"] == "action" and list(map(int, args[4:])) == row["fields"]
                    and int(args[2]) == row["receipt"]["owner"], "归档动作不同")
            return row["receipt"]
        require(op in {"configure", "observe", "step"} and row["type"] == "state", "归档次序不同")
        return row["frame"]


def collect(out, state, games, runtime):
    model = Policy.from_weights(state["policy"]).cuda().double().eval()
    heads = rl.Heads().cuda().double().eval()
    heads.load_state_dict(state["heads"])
    vocab = {rl.resolve_native_card(k).card_id: i for i, k in enumerate(state["identity"]["cards"][1:], 2)}
    deck = tuple(rl.resolve_native_card(k).card_id for k in rl.DECK)
    torch.cuda.set_rng_state(state["cuda_rng"])
    torch.set_rng_state(state["cpu_rng"])
    rows, elapsed = [], 0.
    actor = rl.Actor(model, heads)
    for game in games:
        path = out.with_name(out.name + ".arena") / "traces" / game["native"]["trace"]
        with TemporaryDirectory() as tmp:
            bridge = Archive(path, tmp)
            env = build_ppo_environment_v4(_PinnedOfflineBackend(bridge), ppo_environment_config_v4())
            env.training_identity = runtime
            match = rl.MatchConfig(deck0=deck, deck1=deck, seed=game["seed"], location=15000000)
            start = perf_counter()
            try:
                decisions, report = rl.collect(env, model, heads, vocab, match, runtime["sha256"], actors=(actor, actor))
                elapsed += perf_counter() - start
                require(next(bridge.rows)["type"] == "verified" and next(bridge.rows, None) is None, "终局缺失")
                require(all(report[k] == v for k, v in game.items() if k != "native"), "原生结果不同")
                rows.extend(decisions)
            finally:
                bridge.close()
    return rows, elapsed


def update(state, rows, shared):
    model = Policy.from_weights(state["policy"]).cuda().eval()
    heads = rl.Heads().cuda()
    heads.load_state_dict(state["heads"])
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": rl.RECIPE["actor_lr"]},
                             {"params": heads.parameters(), "lr": rl.RECIPE["critic_lr"]}], weight_decay=0.)
    identity = state["identity"]
    rng = np.random.default_rng(int(identity["options"]["seed"]) + 2**33)
    rng.choice(2**31 - 1, size=identity["arena_games"], replace=False)
    mapping = rl.RolloutBatch._prefix_map if shared else lambda self, ids: None
    with patch.object(rl.RolloutBatch, "_prefix_map", mapping):
        torch.cuda.synchronize()
        start = perf_counter()
        stats = rl.update(model, heads, opt, rows, rng, double=True)
        torch.cuda.synchronize()
        duration = perf_counter() - start
    return duration, stats, (model.state_dict(), heads.state_dict())


def benchmark(out):
    report = audit(out)
    require(report["stages"].get("ppo", {}).get("games", 0) >= 4, "首批尚未完整提交")
    state = torch.load(out / "pending-arena.pt", weights_only=True, map_location="cpu")
    runtime = json.loads((out / "arena-runtime.json").read_text())
    with gzip.open(out / "ppo-1.jsonl.gz") as stream:
        games = [json.loads(line) for line in islice(stream, 4)]
    rl.ops()
    rows, elapsed = collect(out, state, games, runtime)
    previous, before, expected = update(state, rows, False)
    current, after, actual = update(state, rows, True)
    require(before == after, "更新统计发生变化")
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    return {"decisions": len(rows), "archive_seconds": elapsed, "independent_seconds": previous,
            "shared_seconds": current, "speedup": previous / current, "weights_equal": True, **after}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(benchmark(parser.parse_args().out), ensure_ascii=False, allow_nan=False, indent=2))
