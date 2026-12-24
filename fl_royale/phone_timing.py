"""用实体手机的原生命令回执标定两套策略的执行拍。"""

import hashlib
import json
import re
from collections import Counter

import numpy as np

from .hog26_deck import DECK, LIMIT, STRIDE

MODELS = {"hog26_tactics": "student", "firstlight_hog26_legacy": "teacher"}


def validate(profile):
    if profile is None:
        return
    if (
        profile["schema"] != "fl16-phone-command-timing.v1"
        or not re.fullmatch("[0-9a-f]{64}", profile["apk_sha256"])
        or not re.fullmatch("[0-9a-f]{64}", profile["log_sha256"])
    ):
        raise ValueError("手机命令标定缺少安装包或日志摘要")
    deck = profile["human_deck"]
    if tuple(deck[:3]) != DECK[:3] or sorted(deck) != sorted(DECK):
        raise ValueError("手机速猪牌序或三张形态槽与本次镜像对照不符")
    for role in ("student", "teacher"):
        sample = profile[role]
        counts = sample["execution_floor_counts"]
        if (
            type(sample["terminal_tick"]) is not int
            or sample["terminal_tick"] <= 0
            or sum(counts.values()) <= 0
            or any(
                not k.isascii() or not k.isdecimal() or str(int(k)) != k
                or not 1 <= int(k) <= 40 or type(v) is not int or v <= 0
                for k, v in counts.items()
            )
        ):
            raise ValueError(f"{role} 缺少可复用的原生命令时序")


def execution_floors(profile, seed):
    """用独立随机流为每个角色、每个观测拍抽取观测到原生入队的时长，再加一拍。"""
    if profile is None:
        return None
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x464C]))
    floors = []
    for role in ("student", "teacher"):
        counts = sorted(profile[role]["execution_floor_counts"].items())
        ticks, frequencies = zip(*counts)
        observed = np.repeat([int(tick) for tick in ticks], frequencies)
        floors.append(rng.choice(observed, size=LIMIT // STRIDE))
    return tuple(floors)


def profile_from_log(raw, apk_sha256):
    """从两场完整人机对局分别取得命令延迟和同一玩家的卡槽顺序。"""
    completed = {}
    pending = None
    samples = None
    for line in raw.decode("utf-8").splitlines():
        if begin := re.search(r"Local fixture ready ai=(\w+) equipment=(\{.*\})$", line):
            role = MODELS.get(begin[1])
            pending = (role, json.loads(begin[2])) if role else None
            samples = Counter()
            deck = None
            generation = None
            continue
        if pending is None:
            continue
        if cards := re.search(r"开局卡牌等级原值 owner=0((?: \d+=\d+){8})$", line):
            deck = [int(card.split("=")[0]) for card in cards[1].split()]
        elif frame := re.search(r"对局首帧观测 tick=5 generation=(\d+)$", line):
            generation = frame[1]
        elif action := re.search(
            r"AI 命令处理 owner=1 observed=(\d+) tick=(\d+) due=(\d+) card=\d+ receipt=(\{.*\})$", line
        ):
            observed, queued, requested = map(int, action.groups()[:3])
            receipt = json.loads(action[4])
            if (
                generation is None
                or receipt.get("ok") is not True
                or receipt.get("queuedTick") != queued
                or receipt.get("executeTick") != max(queued + 1, requested)
                or observed % STRIDE
            ):
                raise ValueError("手机原生命令回执缺失、拒绝或拍号冲突")
            samples[queued - observed + 1] += 1
        elif terminal := re.search(
            r"对局终局 generation=(\d+) tick=(\d+) winner=(-?[01]) crowns=\[(\d+),(\d+)\]$", line
        ):
            role, equipment = pending
            if terminal[1] == generation:
                completed[role] = {
                    "terminal_tick": int(terminal[2]),
                    "winner": int(terminal[3]),
                    "crowns": [int(terminal[4]), int(terminal[5])],
                    "execution_floor_counts": {str(k): v for k, v in sorted(samples.items())},
                    "human_deck": deck,
                    "human_tower": equipment["human_tower"],
                    "ai_tower": equipment["ai_tower"],
                    "ai_forms": equipment["ai_forms"],
                }
            pending = None
    if completed.keys() != {"student", "teacher"}:
        raise ValueError("需要两套策略各一场带匹配终局的实体手机记录")
    student, teacher = completed["student"], completed["teacher"]
    human_deck = student.pop("human_deck")
    if (
        human_deck is None
        or human_deck != teacher.pop("human_deck")
        or any(
            row["human_tower"] != 159000000 or row["ai_tower"] != 159000000
            or row["ai_forms"] != {"Cannon": 1, "Musketeer": 2, "Skeletons": 1}
            for row in completed.values()
        )
    ):
        raise ValueError("两场手机对局的卡槽、塔兵或 AI 形态与目标配置不符")
    profile = {
        "schema": "fl16-phone-command-timing.v1",
        "apk_sha256": apk_sha256,
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "human_deck": human_deck,
        **completed,
    }
    validate(profile)
    return profile
