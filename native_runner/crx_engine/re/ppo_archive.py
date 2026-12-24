"""只读复核旧版 PPO 归档所需的检查点定位与对局排程。"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Sequence

from native_runner.match_factory import MatchConfig, PRINCESS_TOWER_TROOP_ID

HOG26_CARD_IDS = (27000000, 28000000, 26000021, 26000038,
                  26000030, 26000014, 26000010, 28000011)
DECK_POOL_PATH = Path(__file__).resolve().parents[3] / "artifacts" / "ppo" / "deck_pool.json"
PPO_LOCATION_ID = 15000000


def _load_deck_pool() -> list[dict]:
    return json.loads(DECK_POOL_PATH.read_text())["decks"]


def _hog_entry(pool: Sequence[dict]) -> dict:
    for entry in pool:
        if (set(entry["card_ids"]) == set(HOG26_CARD_IDS)
                and entry["tower_troop_id"] == PRINCESS_TOWER_TROOP_ID
                and tuple(entry["form_availability"]) == (0,) * 8):
            return entry
    raise RuntimeError("deck_pool 中未找到公主塔基础形态 2.6 速猪卡组")


def _match_config(rng: random.Random, hog: dict, pool: Sequence[dict],
                  pool_frac: float) -> MatchConfig:
    def pick() -> dict:
        return rng.choice(pool) if rng.random() < pool_frac else hog
    d0, d1 = pick(), pick()
    return MatchConfig(
        deck0=tuple(d0["card_ids"]), deck1=tuple(d1["card_ids"]),
        deck0_form_availability=tuple(d0["form_availability"]),
        deck1_form_availability=tuple(d1["form_availability"]),
        tower_troop0_id=int(d0["tower_troop_id"]),
        tower_troop1_id=int(d1["tower_troop_id"]),
        seed=rng.randrange(1, 2 ** 31), location=PPO_LOCATION_ID)


def latest_checkpoint(directory: Path) -> Path:
    candidates = []
    for path in directory.glob("ppo-step-*.pt"):
        suffix = path.stem.removeprefix("ppo-step-")
        if not suffix.isdecimal() or suffix != f"{int(suffix):08d}" or path.is_symlink():
            raise ValueError(f"异常的 PPO 检查点路径：{path}")
        candidates.append((int(suffix), path))
    if not candidates:
        raise ValueError("没有可复核的 PPO 归档检查点")
    return max(candidates)[1]
