"""单轮原生博弈恢复。仅提交完整更新批次和已封口的逐局日志。"""

import gzip
import hashlib
import io
import json
import os
import uuid

import torch

from . import arena_runtime, volume


class Progress:
    def __init__(self, out, key, modules, *, resume):
        self.out = out
        self.path = out / "arena-progress.pt"
        self.key = key
        self.modules = modules
        self.stages = {}
        self.resuming = resume
        if resume:
            raw = self.path.read_bytes()
            if hashlib.sha256(raw[32:]).digest() != raw[:32]:
                raise ValueError("博弈断点摘要不符")
            state = torch.load(io.BytesIO(raw[32:]), weights_only=True, map_location="cpu")
            if state["key"] != key or state["modules"].keys() != modules.keys():
                raise ValueError("博弈断点与本次环境、数据或配方不符")
            self.stages = state["stages"]
            if self.key["offline"]:
                done = sum(item["report"]["count"] for item in self.stages.values())
                arena_runtime.space_check(out.parent, 2 * key["identity"]["arena_games"] - done)
            for name, module in modules.items():
                module.load_state_dict(state["modules"][name])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["cuda"])
        else:
            if self.path.exists():
                raise FileExistsError(self.path)
            self.save()

    def save(self):
        state = {
            "key": self.key,
            "stages": self.stages,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "modules": {name: module.state_dict() for name, module in self.modules.items()},
        }
        buf = io.BytesIO()
        torch.save(state, buf)
        raw = buf.getbuffer()
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(hashlib.sha256(raw).digest())
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)
        fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def journal(self, path, rng, counters):
        stage = self.stages.get(path.name)
        log = volume.Journal(path)
        if stage:
            prefix = stage["length"]
            with path.open("rb") as stream:
                raw = stream.read(prefix)
            if len(raw) != prefix:
                raise ValueError("断点日志长度不足")
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                for line in stream:
                    if self.key["offline"]:
                        arena_runtime.verify_trace(self.out, json.loads(line))
                    log.count += 1
                    log.sha.update(line)
            if log.report() != stage["report"]:
                raise ValueError("断点日志摘要或场次不符")
            rng.bit_generator.state = stage["rng"]
            counters.update(stage["counters"])
            if path.stat().st_size > prefix:
                # 原文件保留作中断现场，只有已提交的前缀可继续追加。
                tmp = path.with_suffix(".recover")
                tmp.write_bytes(raw)
                os.link(path, path.with_suffix(".interrupted-" + uuid.uuid4().hex))
                tmp.replace(path)
        elif self.resuming and path.exists():
            path.rename(path.with_suffix(".interrupted-" + uuid.uuid4().hex))
        return log

    def commit(self, log, rng, counters, target):
        stop = (self.out / "PAUSE").exists()
        if log.count != target and log.count % 64 and not stop:
            return
        log.stream.close()
        with log.path.open("rb") as f:
            os.fsync(f.fileno())
        self.stages[log.path.name] = {
            "length": log.path.stat().st_size,
            "report": log.report(),
            "rng": rng.bit_generator.state,
            "counters": counters.copy(),
        }
        self.save()
        print(f"已提交 {log.path.name} 的 {log.count}/{target} 局", flush=True)
        if stop:
            raise SystemExit("已在完整更新后暂停。移走 PAUSE 文件后用 --resume-games 恢复。")
        if log.count < target:
            if self.key["offline"]:
                arena_runtime.space_check(self.out.parent, 64)
            log.open_member()
