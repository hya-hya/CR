"""从独立原生内存轨迹统计速猪行为。时间关联只用于诊断，不作为动作奖励或击杀归因。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import zstandard

from native_runner.training.replay252k import arena_runtime, duel, volume


def behavior(out, game):
    arena_runtime.verify_trace(out, game)
    evidence = game["native"]
    path = out.with_name(out.name + ".arena") / "traces" / evidence["trace"]
    data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != evidence["jsonl_sha256"]:
        raise ValueError("内存帧摘要不符")
    us = game["hog_owner"]
    stats = Counter(games=1, wins=int(game["result"][us] == 1), fireball_low=0, tower_fell_after_fireball=0,
                    low_tower_games=0, affordable_fireball_games=0, affordable_fireball_windows=0,
                    switch=0, fireball=0, right=0, save_to_five=0, clear_without_damage=0, hog_after_clear=0)
    last_lane = None
    hand_history = []
    seen_windows = set()
    previous_cell = {}
    last_play = None
    stats.update(consecutive_same=0, adjacent=0, repeats_after_cycle=0, after_cycle=0)
    stats.update(repeated_four=0, windows_four=0, same_cell=0, return_plays=0, log=0)
    pressure = [None, None]
    towers = {}
    previous = [0, 0, 0, 0]
    cleared = -1000
    last_defense = [-1000, -1000]
    defended = [False, False]
    stats["deployed_clear_without_damage"] = 0
    spells = []
    tick = water = -1
    saved = False
    for line in data.splitlines():
        row = orjson.loads(line)
        if row["type"] == "action" and row["receipt"]["owner"] == us:
            if row["receipt"]["queuedTick"] != tick:
                raise ValueError("出牌和决策帧时序不符")
            _, card, x, y, *_ = row["fields"]
            lane = int(x >= 9000)
            stats["plays"] += 1
            # 只度量同一局中的重复，不跨局使用上次落点或出牌序列。
            hand_history.append(card)
            if len(hand_history) >= 4:
                window = tuple(hand_history[-4:])
                stats["windows_four"] += 1
                stats["repeated_four"] += int(window in seen_windows)
                seen_windows.add(window)
            cell = (x // 1000, y // 1000)
            if last_play is not None:
                stats["adjacent"] += 1
                stats["consecutive_same"] += int(last_play == cell)
            last_play = cell
            if len(hand_history) >= 6:
                stats["after_cycle"] += 1
                stats["repeats_after_cycle"] += int(hand_history[-6] == card)
            if card in previous_cell:
                stats["return_plays"] += 1
                stats["same_cell"] += int(cell == previous_cell[card])
            previous_cell[card] = cell
            stats["below_four"] += int(water < 40000)
            stats["water_raw"] += water
            # 只统计入侵前两秒到解围时，在同路己方半场部署防守单位的片段。
            if card in duel.HOG[1:-2] and (y > 16000 if us else y < 16000):
                last_defense[lane] = tick
                if pressure[lane] is not None:
                    defended[lane] = True
            if card == duel.HOG[0]:
                stats["hog"] += 1
                normalized = cell if us else (17 - cell[0], 31 - cell[1])
                stats[f"hog_cell_{normalized[0]}_{normalized[1]}"] += 1
                stats["right"] += int(lane == us)
                if last_lane is not None:
                    stats["next_hog"] += 1
                    stats["switch"] += int(last_lane != lane)
                last_lane = lane
                if tick - cleared <= 80:
                    stats["hog_after_clear"] += 1
                    cleared = -1000
            if card in duel.HOG[-2:]:
                stats["fireball" if card == duel.HOG[-2] else "log"] += 1
                # 只统计目标靠近存活敌方公主塔的火球，滚木轨迹无法用落点直接归因。
                target = 2 * (1 - us) + lane
                if (card == duel.HOG[-2] and 0 < hp[target] <= maximum[target] / 10
                        and (x - (3500, 14500)[lane]) ** 2 + (y - (6500 if us else 25500)) ** 2 <= 2500 ** 2):
                    stats["fireball_low"] += 1
                    spells.append((tick, target))
            saved = False
        if row["type"] != "state":
            continue
        frame = row["frame"]["ordinary"]
        if frame["tick"] == tick:
            continue
        tick = frame["tick"]
        invaded = [False, False]
        hp = [0] * 4
        if tick == 0:
            maximum = [0] * 4
        for obj in frame["objects"]:
            if obj.get("null") or not obj.get("hp") or obj["hp"] < 0:
                continue
            oid, owner, x, y = obj["nativeObjectId"], obj["owner"], obj["x"], obj["y"]
            lane = int(x >= 9000)
            if tick == 0 and obj["cardId"] == -1 and x in (3500, 14500) and y == (25500 if owner else 6500):
                towers[oid] = owner * 2 + lane
                maximum[owner * 2 + lane] = obj["maxHp"]
            if oid in towers:
                hp[towers[oid]] = obj["hp"]
            elif owner == 1 - us and obj["cardId"] > 0 and (y > 16000 if us else y < 16000):
                invaded[lane] = True
        if len(towers) != 4 or min(maximum) <= 0:
            raise ValueError("首帧边塔缺失")
        if any(a and not b for a, b in zip(previous, hp, strict=True)):
            for t, target in spells:
                if previous[target] and not hp[target] and tick - t <= 50:
                    stats["tower_fell_after_fireball"] += 1
        previous = hp
        if not 130 <= tick < 6000 or frame["ended"]:
            continue
        player = frame["players"][us]
        water = player["elixirRaw"]
        # 只记可观察的低血量机会，不假设法术在该卡级下必能击杀。
        if any(0 < hp[i] <= maximum[i] / 10 for i in (2 * (1 - us), 2 * (1 - us) + 1)):
            stats["low_tower_games"] = 1
            if any(c["cardId"] == duel.HOG[-2] and c["cost"] * 10000 <= water for c in player["hand"]):
                stats["affordable_fireball_games"] = 1
                stats["affordable_fireball_windows"] += 1
        # 在同一个出牌间隔内，观察从四费区间继续蓄到五费。
        if not saved and 40000 <= water < 50000:
            saved = True
        elif saved and water >= 50000:
            stats["save_to_five"] += 1
            saved = False
        for lane in (0, 1):
            life = hp[us * 2 + lane]
            if invaded[lane] and pressure[lane] is None and life > 0:
                pressure[lane] = tick, life
                defended[lane] = tick - last_defense[lane] <= 40
                stats["invasions"] += 1
            elif not invaded[lane] and pressure[lane] is not None:
                start, initial = pressure[lane]
                if life == initial and tick - start <= 160:
                    stats["clear_without_damage"] += 1
                    stats["deployed_clear_without_damage"] += int(defended[lane])
                    cleared = tick
                pressure[lane] = None
    if stats["plays"] != game["plays"][us] or tick != game["ticks"]:
        raise ValueError("终局或出牌统计与原生记录不符")
    return stats


def summarize(out):
    report = json.loads((out / "result.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    identity = json.loads((out / "arena-runtime.json").read_text())
    arena_runtime.verify_record(identity, "fl16-offline", report["runtime"])
    games = list(volume.read(out, report["journal"], "duel-1.jsonl.gz"))
    if (len(games) != volume.evaluation_target(report) or report["transfer"] is not None or report["frozen"] != audit["frozen"]
            or audit["matches"] != len(games) or audit["rejected"] != 0
            or audit["executed"] != sum(g["executed"] for g in games)
            or any(audit[k] != v or report[k] != v for k, v in duel.summary(games).items())):
        raise ValueError("缺少独立换边评估")
    total = Counter()
    layout, wins = [], []
    for game in games:
        metrics = behavior(out, game)
        total.update(metrics)
        layout.append((game["seed"], game["hog_owner"], game["deck"]))
        wins.append(metrics["wins"])
    if (len({g["seed"] for g in games}) != len(games) // 2
            or any(a[:2] != (b[0], 0) or b[1] != 1 or a[2] != b[2]
                   for a, b in zip(layout[::2], layout[1::2], strict=True))):
        raise ValueError("缺少同种子同卡组换边对")
    cells = {k: total.pop(k) for k in list(total) if k.startswith("hog_cell_")}
    if cells:
        modal = max(cells, key=cells.get)
        total["hog_modal_count"] = cells[modal]
    result = dict(total, hog_modal_cell=modal.removeprefix("hog_cell_") if cells else None,
                  mean_elixir=total["water_raw"] / (10000 * total["plays"]),
                  frozen=report["frozen"], runtime=report["runtime"])
    return result, layout, np.array(wins).reshape(-1, 2).mean(1)


def paired(delta):
    samples = np.random.default_rng(71).choice(delta, size=(10000, len(delta))).mean(1)
    return dict(win_delta=delta.mean(), paired_95=np.quantile(samples, [.025, .975]).tolist())


def compare(paths):
    rows = {}
    results = {}
    for path in paths:
        result, layout, wins = summarize(path)
        if rows:
            if (layout != fixtures or result["frozen"]["general"] != first["frozen"]["general"]
                    or result["runtime"] != first["runtime"]):
                raise ValueError("配对排程、对手或环境不同")
            result["versus"] = {key: paired(wins - other) for key, other in results.items()}
        else:
            first, fixtures = result, layout
        results[str(path)] = wins
        rows[str(path)] = result
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    print(json.dumps(compare(parser.parse_args().runs), ensure_ascii=False, indent=2))
