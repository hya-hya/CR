"""师生对局的原生执行证据。只消费各自可见的动作事件和双方公开的塔血。"""

import math
from collections import Counter
from functools import cache
from itertools import pairwise
from statistics import mean, median

from native_runner.arena import world_to_cell
from native_runner.contracts import ActionKind

from .hog26_deck import DECK, FIRST, LIMIT, STRIDE, TEACHER_FIRST
from .on_device.python.spell_placement import SPELLS
from .phone_timing import execution_floors
from .reward_match import OPPONENTS
from .training import FIRST_FRAME, MIN_EXECUTION_TICKS

ABILITY = "Musketeer_hero_Ability"
EDGES = {"cooldown_started", "charge_consumed", "ready_to_casting_state"}
UNATTESTED = {
    "ability_runtime_missing_during_attestation",
    "ability_runtime_identity_not_unique",
    "ability_runtime_has_no_execution_edge",
}


def empty_side():
    return {
        "requests": [],
        "queued": [],
        "plays": [],
        "targets": [],
        "rejected": [],
        "ability_requests": [],
        "ability_queued": [],
        "ability_executed": [],
        "ability_unattested": [],
    }


class BattleAudit:
    def __init__(self):
        self.tails = [None, None]
        self.sides = [empty_side() for _ in range(2)]
        self.life = []
        self.maximum = None
        self.last_tick = None

    def observe(self, obs):
        tick = obs[0].tick
        if obs[0].truncated or obs[1].truncated:
            raise ValueError("师生原生观测被截断")
        if tick != obs[1].tick or (self.last_tick is not None and tick != self.last_tick + 1):
            raise ValueError("师生对局拍号缺失或矛盾")
        towers = obs[0].towers
        if len(towers) != 6 or towers != obs[1].towers:
            raise ValueError("师生六塔记录不一致")
        if self.maximum is None:
            self.maximum = [t.max_hitpoints for t in towers]
        if any((t.entity_id, t.owner, t.max_hitpoints) != (i, i // 3, self.maximum[i]) for i, t in enumerate(towers)):
            raise ValueError("六塔编号、归属或上限冲突")
        self.last_tick = tick
        hp = [t.hitpoints for t in towers]
        if not self.life or self.life[-1][1] != hp:
            self.life.append([tick, hp])
        for owner in (0, 1):
            events = obs[owner].events
            side = self.sides[owner]
            fresh = []
            for event in reversed(events):
                if event is self.tails[owner]:
                    break
                if event.owner == owner and event.event_type in (
                    "card_form_command_queued",
                    "action_executed",
                    "action_rejected",
                    "ability_command_queued",
                    "action_unattested",
                ):
                    fresh.append(event)
            self.tails[owner] = events[-1] if events else None
            for e in reversed(fresh):
                if e.event_type == "card_form_command_queued":
                    side["queued"].append([e.tick, e.data["expected_execution_tick"], e.card_id])
                elif e.event_type == "action_rejected":
                    side["rejected"].append([e.tick, e.data.get("requested_tick"), e.card_id])
                elif (
                    e.event_type == "ability_command_queued" or e.data.get("kind") == ActionKind.ACTIVATE_ABILITY.value
                ):
                    if e.data.get("ability_id") != ABILITY:
                        raise ValueError("技能身份与速猪卡组不一致")
                    due = e.data["expected_execution_tick"]
                    if e.event_type == "ability_command_queued":
                        side["ability_queued"].append([e.tick, e.entity_id, due, e.data["attestation_deadline_tick"]])
                        continue
                    if e.tick != e.data["observed_execution_tick"]:
                        raise ValueError("技能核验拍号冲突")
                    item = [e.data["requested_tick"], e.entity_id, due, e.tick]
                    if e.event_type == "action_unattested":
                        if e.tick != e.data["attestation_deadline_tick"]:
                            raise ValueError("技能未核验回执与截止拍冲突")
                        side["ability_unattested"].append([*item, e.data["reason"]])
                    elif e.data.get("fair_ability_activation_exact") is True:
                        side["ability_executed"].append([*item, list(e.data["ability_execution_evidence"])])
                    else:
                        raise ValueError("技能执行缺少原生证据")
                elif e.data.get("kind") == ActionKind.PLAY_CARD.value:
                    side["plays"].append([e.tick, e.data["requested_tick"], e.card_id])
                    # 执行事件的位置来自已提交的原生命令目标，不能当成实体出生点。
                    if e.position is None:
                        raise ValueError("已执行普通牌缺少目标格")
                    x, y = world_to_cell(*e.position)
                    side["targets"].append(x + 18 * y)

    def request(self, tick, actions):
        for owner, seq in actions.items():
            for action in seq:
                if action.kind == ActionKind.PLAY_CARD:
                    self.sides[owner]["requests"].append(tick)
                elif action.kind == ActionKind.ACTIVATE_ABILITY:
                    if action.ability_id != ABILITY:
                        raise ValueError("技能请求身份不符")
                    self.sides[owner]["ability_requests"].append([tick, action.source_entity])

    def report(self):
        return {"sides": self.sides, "max_hp": self.maximum, "tower_hp": self.life}


def tower_losses(audit, owner):
    """国王塔被摧毁时只计实际掉塔，皇冠由引擎单独给出。"""
    losses = []
    previous = audit["max_hp"]
    for tick, hp in audit["tower_hp"]:
        for i in range(3 * owner, 3 * owner + 3):
            if previous[i] > 0 and hp[i] == 0:
                losses.append([tick, i])
        previous = hp
    return losses


def summarize(rows):
    report = {}
    for role, offset in (("student", 0), ("teacher", 1)):
        first, counts, drops, first_damage = [], [], [], []
        requests = rejects = due_after_terminal = 0
        latency = Counter()
        ability_requests = ability_executed = 0
        for row in rows:
            owner = row["student_owner"] ^ offset
            audit = row["audit"]
            side = audit["sides"][owner]
            requests += len(side["requests"])
            ability_requests += len(side["ability_requests"])
            ability_executed += len(side["ability_executed"])
            rejects += len(side["rejected"])
            due_after_terminal += sum(due > row["terminal_tick"] for _, due, _ in side["queued"])
            plays = side["plays"]
            counts.append(len(plays))
            latency.update(executed - requested for executed, requested, _ in plays)
            if plays:
                first.append(plays[0][0])
            drops.append(tower_losses(audit, owner))
            team = slice(3 * owner, 3 * owner + 3)
            for tick, hp in audit["tower_hp"]:
                if hp[team] != audit["max_hp"][team]:
                    first_damage.append(tick)
                    break
        losses = []
        for i in range(3):
            times = [d[i][0] for d in drops if len(d) > i]
            losses.append({"games": len(times), "median_tick": median(times) if times else None})
        report[role] = {
            "games": len(rows),
            "requests": requests,
            "ability_requests": ability_requests,
            "ability_executed": ability_executed,
            "ability_unconfirmed": ability_requests - ability_executed,
            "executed": sum(counts),
            "execution_delay_ticks": {str(k): v for k, v in sorted(latency.items())},
            "rejected": rejects,
            "due_after_terminal": due_after_terminal,
            "no_play": counts.count(0),
            "first_tick_median": median(first) if first else None,
            "plays_mean": mean(counts),
            "plays_median": median(counts),
            "damaged_games": len(first_damage),
            "first_damage_tick_median": median(first_damage) if first_damage else None,
            "tower_losses": losses,
        }
    if rows and all("spell_placement" in row for row in rows):
        samples = [s for row in rows for s in row["spell_placement"]]
        report["student"]["spell_placement"] = {
            "executed": len(samples),
            "with_alternatives": sum(cells > 1 for _, _, _, cells in samples),
            "mean_fraction_of_best": mean(q / best for _, q, best, _ in samples) if samples else None,
        }
    return report


@cache
def _skill_grace():
    from native_runner.battle_env import ability_attestation_grace_ticks

    from .on_device.python.local_v16 import local_bundle

    return ability_attestation_grace_ticks(local_bundle().ability_specs[ABILITY].cast_time_ms)


def verify_abilities(side, end, first=FIRST):
    """已入队但没有控制器变化的技能不计梯度。终局可早于核验期限。"""
    pending = {}
    for tick, source, due, deadline in side["ability_queued"]:
        if (
            any(type(x) is not int for x in (tick, source, due, deadline))
            or not first <= tick < min(LIMIT, end)
            or tick % STRIDE
            or not tick < due <= tick + 40
            or deadline != due + _skill_grace()
            or source < 0
            or tick in pending
        ):
            raise ValueError("技能入队记录无效")
        pending[tick] = (source, due, deadline)
    if any(type(x) is not int for request in side["ability_requests"] for x in request) or side["ability_requests"] != [
        [tick, source] for tick, (source, _, _) in pending.items()
    ]:
        raise ValueError("技能请求与原生入队记录不符")
    for confirmed, key in ((True, "ability_executed"), (False, "ability_unattested")):
        for tick, source, due, observed, evidence in side[key]:
            queued = pending.pop(tick, None)
            if (
                not queued
                or queued[:2] != (source, due)
                or any(type(x) is not int for x in (tick, source, due, observed))
                or not due <= observed <= min(end, queued[2])
                or not evidence
                or (
                    confirmed
                    and (
                        not isinstance(evidence, list)
                        or not all(isinstance(x, str) and x in EDGES for x in evidence)
                        or len(set(evidence)) != len(evidence)
                    )
                )
                or (
                    not confirmed
                    and (observed != queued[2] or not isinstance(evidence, str) or evidence not in UNATTESTED)
                )
            ):
                raise ValueError("技能执行证据与请求、施法者或排期不符")
    if any(deadline <= end for _, _, deadline in pending.values()):
        raise ValueError("技能已到核验期限却没有回执")


def verify_audit(row):
    """逐条核对原生入队与轮转。只有排期晚于已核验终局的请求可无执行回执。"""
    audit = row["audit"]
    end = row["terminal_tick"]
    maximum = audit["max_hp"]
    life = audit["tower_hp"]
    if (
        len(maximum) != 6
        or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in maximum)
        or not life
        or life[0] != [0, maximum]
        or len(audit["sides"]) != 2
    ):
        raise ValueError("首拍塔血或阵营缺失")
    previous = -1
    for tick, hp in life:
        if (
            type(tick) is not int
            or not previous < tick <= end
            or len(hp) != 6
            or not all(type(x) in (int, float) and 0 <= x <= y for x, y in zip(hp, maximum, strict=True))
        ):
            raise ValueError("塔血或拍号无效")
        previous = tick
    final = life[-1][1]
    crowns = [3 if final[k] == 0 else int(final[k + 1] == 0) + int(final[k + 2] == 0) for k in (3, 0)]
    if crowns != row["crowns"]:
        raise ValueError("终局皇冠与塔血矛盾")
    for owner, side in enumerate(audit["sides"]):
        student = owner == row["student_owner"]
        first = FIRST if student else TEACHER_FIRST
        deck = DECK if student else OPPONENTS[row["opponent"]][0]
        if side["ability_requests"] and deck != DECK:
            raise ValueError("未装备英雄的卡组提交了技能")
        verify_abilities(side, end, first)
        queued = side["queued"]
        plays = side["plays"]
        if (
            not plays
            or side["rejected"]
            or Counter(side["requests"]) != Counter(requested for requested, _, _ in queued)
            or len({tuple(item) for item in queued}) != len(queued)
            or any(a[0] > b[0] for a, b in pairwise(plays))
            or any(
                type(requested) is not int
                or type(due) is not int
                or type(card) is not int
                or requested % STRIDE
                or not (first <= requested < min(LIMIT, end) and requested < due <= requested + 40 and card in deck)
                for requested, due, card in queued
            )
            or Counter(map(tuple, plays))
            != Counter((due, requested, card) for requested, due, card in queued if due <= end)
        ):
            raise ValueError(f"阵营 {owner} 没有实际出牌、存在拒绝或请求与原生回执不符")


def verify_placements(row):
    """用已执行普通牌的请求拍核对学生采样格与提交给引擎的世界格。"""
    owner = row["student_owner"]
    side = row["audit"]["sides"][owner]
    cells = row["sampled_cells"]
    excluded = len(side["queued"]) - len(side["plays"]) + len(side["ability_requests"]) - len(side["ability_executed"])
    if not len(cells) + len(side["ability_executed"]) <= row["trained_decisions"] == row["decisions"] - excluded:
        raise ValueError("实际训练决策数与原生执行记录不一致")
    if not (
        0 < row["placement_decisions"] == len(cells) == len(side["plays"]) == len(side["targets"]) <= row["decisions"]
    ):
        raise ValueError("落点梯度数量与原生执行记录不符")
    for (tick, cell), (_, requested, _), target in zip(cells, side["plays"], side["targets"], strict=True):
        if (
            type(cell) is not int
            or not 0 <= cell < 576
            or type(target) is not int
            or tick != requested
            or (cell if owner else 575 - cell) != target
        ):
            raise ValueError("学生采样格与已执行普通牌目标格不符")
    if "spell_placement" in row:
        spells = [requested for _, requested, card in side["plays"] if card in SPELLS]
        samples = row["spell_placement"]
        if [tick for tick, *_ in samples] != spells or any(
            not (math.isfinite(best) and 0 < quality <= best and type(count) is int and 1 <= count <= 576)
            for _, quality, best, count in samples
        ):
            raise ValueError("法术落点监督与原生执行记录不一致")


def verify_windows(rows, timing, *, phone_timing=None):
    """按独立世界的终局拍复算两侧窗口，提前终局的世界不能由其他世界补数。"""
    ends = [min(LIMIT, row["terminal_tick"]) for row in rows]
    windows = [len(range(FIRST, end, STRIDE)) for end in ends]
    teacher = [len(range(TEACHER_FIRST, end, STRIDE)) for end in ends]
    for row, n in zip(rows, windows, strict=True):
        # 临界复算发生在提交前，最终没有执行的落点也可能触发过复算。
        if type(row.get("first_frame")) is not int or row["first_frame"] != FIRST_FRAME:
            raise ValueError("端上首帧缺失或拍号不符")
        floors = execution_floors(phone_timing, row["seed"]) if phone_timing is not None else None
        for owner, side in enumerate(row["audit"]["sides"]):
            role = int(owner != row.get("student_owner"))
            for requested, due in [(t, d) for t, d, _ in side["queued"]] + [
                (t, d) for t, _, d, _ in side["ability_queued"]
            ]:
                floor = MIN_EXECUTION_TICKS if floors is None else floors[role][requested // STRIDE]
                if due - requested < floor:
                    raise ValueError("命令执行早于本局标定执行拍")
        sampled = len(row["audit"]["sides"][row["student_owner"]]["queued"])
        if not (
            row["windows"] == n
            and 0 < row["decisions"] <= n
            and 0 <= row["boundary_changes"] <= row["boundary_checks"] <= row["decisions"] + sampled
        ):
            raise ValueError("学生端上决策或临界复算记录不完整")
    if (
        timing["student_windows"] != sum(windows)
        or timing["student_scored_windows"] != sum(r["decisions"] for r in rows)
        or timing["teacher_views"] != sum(teacher)
        or timing["decision_windows"] != max(teacher)
    ):
        raise ValueError("师生推理窗口与逐局记录不符")


def parity_summary(rows):
    checks = []
    for row in rows:
        samples = row["parity"]
        if not samples:
            raise ValueError("缺少学生首次推理对照")
        previous = FIRST - 1
        for sample in samples:
            if (
                sample["rows"] != 1
                or sample["tick"] % STRIDE
                or not previous < sample["tick"] < min(LIMIT, row["terminal_tick"])
                or not 0 <= sample["probability_max"] <= 5e-5
                or not 0 <= sample["joint_max"] <= 5e-4
            ):
                raise ValueError("学生同批比对记录异常")
            previous = sample["tick"]
        checks.extend(samples)
    result = {"parity_rows": len(checks)}
    for key in ("boundary_checks", "boundary_changes"):
        result[key] = sum(row[key] for row in rows)
    for key in ("joint_max", "grid_max", "context_max", "probability_max"):
        if not all(math.isfinite(r[key]) and r[key] >= 0 for r in checks):
            raise ValueError("学生同批比对出现非有限误差")
        result[key] = max(r[key] for r in checks)
    return result
