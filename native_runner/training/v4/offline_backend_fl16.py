"""连接独立的 16.635.1 无界面训练引擎，所有状态只取自游戏线程的原子内存帧。"""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import cache
import gzip
import hashlib
import ipaddress
import json
import orjson
import math
import os
from pathlib import Path
import re
import socket
import time
from types import SimpleNamespace
import uuid

from fl_royale.tools.engine_profiles import V16
from fl_royale.tools.local_collection import collection
from native_runner.contracts import content_hash
from native_runner.native_types import NATIVE_OBJECT_ID_ENTITY_KEY_TAG, RunnerError, decode_native_card_parameter

PACKAGE = "com.firstlight.ppo"
SOCKET_NAME = "firstlight.ppo.v16"
FACTORY = "native_runner.training.v4.offline_backend_fl16:fl16_backend"
# 引擎启动时把已核验的 assets/fingerprint.json 中的 \/ 重写为 /，其余字节不变。
# 从原始底包复算，和实际测得的摘要一起绑定续训，不能在局间切换。
RUNTIME_FINGERPRINT = "b9431ef21559959babfcbfb1d847f2a0bfd1c0c94804e452fa9c63aec52932c3"
_MAX_RESPONSE = 1024 * 1024
_MAX_INPUT = 65536


@cache
def _catalog():
    return collection(True)


@cache
def _ability_specs():
    from native_runner.card_specs import build_ability_specs

    return {spec.ability_id: spec for spec in build_ability_specs()}


def _training_snapshot(raw, generation):
    """只扩展训练包实读的技能字段，不改变其他采集器的观测语义。"""
    from native_runner.rich_synth import synth_rich_snapshot
    from native_runner.rich_telemetry_adapter import (
        ABILITY_BUTTON_STATE_LABELS, ABILITY_QUEUEABLE_BUTTON_STATES, _rich_player, normalized_ability_cooldown_ms,
    )

    snapshot = synth_rich_snapshot(raw, generation)
    players = dict(snapshot.players)
    for owner, player in enumerate(raw["players"]):
        base = players[owner]
        controllers = player.get("abilityRuntime")
        if controllers is None or not base.owner_root_validated:
            players[owner] = replace(base, ability_runtime=None)
            continue
        if not isinstance(controllers, list) or len(controllers) > 2:
            raise RunnerError("技能控制器列表无效")
        if not controllers:
            continue
        abilities = []
        for controller in controllers:
            data = dict(controller)
            spec = _ability_specs().get(data["actionDataName"])
            button = _integer(data["buttonState"], "buttonState")
            cost = _integer(data.pop("elixirCost"), "elixirCost")
            if (spec is None or spec.elixir_cost != cost or not 0 <= button < len(ABILITY_BUTTON_STATE_LABELS)
                    or normalized_ability_cooldown_ms(spec) != data["configuredCooldownMs"]):
                # 版本新增的技能没有可信的冻结定义，不能生成候选。
                players[owner] = replace(base, ability_runtime=None)
                break
            members = []
            for oid in data.pop("championObjectIds"):
                entity = snapshot.objects_by_native_object_id.get(_integer(oid, "championObjectId"))
                if entity is None or entity.owner != owner:
                    raise RunnerError("技能控制器与同拍场上实体不一致")
                members.append(entity.entity_key)
            data.update(buttonStateLabel=ABILITY_BUTTON_STATE_LABELS[button],
                        available=button in ABILITY_QUEUEABLE_BUTTON_STATES,
                        maxCharges=spec.charges or 0, championEntityKeys=members)
            abilities.append(data)
        else:
            typed = _rich_player(
                {"owner": owner, "ownerRootValidated": True, "ownerEntityKey": base.owner_entity_key,
                 "abilityRuntime": abilities, "evolutionRuntime": None},
                owner=owner, ordinary_player=player,
            )
            players[owner] = replace(base, ability_runtime=typed.ability_runtime)
    return replace(snapshot, players=players)


def _integer(value, name: str) -> int:
    if type(value) is not int:
        raise RunnerError(f"训练桥的 {name} 不是整数")
    return value


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity(remote: dict, client_sha: str, expected_probe: str | None) -> dict:
    if (remote.get("service") != "fl16-ppo-bridge" or _integer(remote.get("version"), "version") != 2
            or remote.get("package") != PACKAGE or remote.get("protocol") != "cr-offline-ppo-v1"
            or remote.get("offline_only") is not True or remote.get("synchronous_steps") is not True
            or remote.get("owners") != [0, 1] or any(type(o) is not int for o in remote["owners"])
            or remote.get("engine_version") != V16.apk_version or remote.get("abi") != "arm64-v8a"
            or remote.get("engine_sha256") != V16.libg_sha256
            or remote.get("content_sha256") != V16.scdb_sha256
            or remote.get("fingerprint_sha256") not in (V16.fingerprint_sha256, RUNTIME_FINGERPRINT)):
        raise RunnerError("16.635.1 离线包、协议、引擎或资源实测指纹不匹配")
    probe = remote.get("probe_sha256")
    if (not isinstance(probe, str) or not re.fullmatch("[a-f0-9]{64}", probe)
            or (expected_probe is not None and probe != expected_probe)):
        raise RunnerError("设备上的原生训练桥与构建回执不符")
    # 原生服务和 Python 两端的实现均参与契约指纹。通用包装器继续核对双边、同步和离线声明。
    build = dict(probe_sha256=probe, client_sha256=client_sha, package=PACKAGE,
                 fingerprint_sha256=remote["fingerprint_sha256"], version=remote["version"])
    return {**remote, **build, "backend_sha256": content_hash(build)}


def _match_payload(match) -> dict:
    if hasattr(match, "to_replay_dict"):
        payload = match.to_replay_dict()
        level = match.king_tower_level
    elif isinstance(match, dict):
        payload = copy.deepcopy(match)
        level = payload.get("king_tower_level")
    else:
        raise RunnerError("训练需要 MatchConfig 或完整的原生对局配置")
    if payload.get("cmd") != [] or payload.get("evt") != []:
        raise RunnerError("新局必须显式携带空 cmd 和 evt 数组")
    battle = payload.get("battle")
    if not isinstance(battle, dict) or not -2**31 <= _integer(payload.get("rndSeed"), "rndSeed") < 2**31:
        raise RunnerError("缺少双边配置或种子超出有符号 32 位范围")
    if level is not None and not 1 <= _integer(level, "国王塔等级") <= 16:
        raise RunnerError("国王塔等级不在有效范围")
    if (not 0 < _integer(payload.get("endTick"), "endTick") <= 7200
            or _integer(battle.get("location"), "location") <= 0 or _integer(battle.get("gamemode"), "gamemode") <= 0):
        raise RunnerError("地图、规则或对局时长无效")
    _, cards, towers = _catalog()
    for owner in (0, 1):
        deck = battle.get(f"deck{owner}", {})
        avatar = battle.get(f"avatar{owner}", {})
        if (not isinstance(avatar, dict) or not isinstance(deck, dict)
                or _integer(avatar.get("accountID.lo"), "账号低位") != owner + 1
                or _integer(avatar.get("accountID.hi"), "账号高位") != 0):
            raise RunnerError("玩家配置缺失或阵营不符")
        rows, supports = deck.get("sp"), deck.get("sc")
        if (not isinstance(rows, list) or len(rows) != 8 or not isinstance(supports, list) or len(supports) != 1
                or not isinstance(supports[0], dict) or _integer(supports[0].get("d"), "塔兵") not in towers
                or any(not isinstance(row, dict) or _integer(row.get("d"), "卡牌") not in cards for row in rows)
                or len({row["d"] for row in rows}) != 8):
            raise RunnerError("16.635.1 训练要求八张不同的有效卡牌和一种有效塔兵")
        choices = {}
        for slot, row in enumerate(rows):
            spec = cards[row["d"]]
            form = _integer(row.get("el", 0), "el")
            if form not in (0, 1, 2) or form & ~((1, 2, 3, 0, 0, 0, 0, 0)[slot] & spec["forms"]):
                raise RunnerError(f"卡牌 {row['d']} 的形态与第 {slot} 槽不符")
            if form:
                choices[spec["name"]] = form
            # l 是各稀有度从零起算的索引，不能直接写国王塔等级。
            if level is not None:
                row["l"] = max(0, spec["level"] + level - 16)
            elif "l" in row and not 0 <= _integer(row["l"], "卡牌等级索引") <= spec["level"]:
                raise RunnerError("卡牌等级索引超出当前稀有度的范围")
        if "cf" in deck and deck["cf"] != choices:
            raise RunnerError("形态选择和牌组槽位不一致")
        if choices:
            deck["cf"] = choices
        if level is not None:
            supports[0]["l"] = max(0, towers[supports[0]["d"]] + level - 16)
            if level == 16:
                avatar["expLevel"] = 75
    return payload


def prepare_training_match(match):
    """卡组池按牌名排序，把已选形态连同原牌一起移到实际可装备的槽。"""
    changes = {}
    for owner in (0, 1):
        deck = getattr(match, f"deck{owner}")
        forms = getattr(match, f"deck{owner}_form_availability")
        if all(form in (0, 1, 2) and not (form & ~allowed)
               for form, allowed in zip(forms, (1, 2, 3, 0, 0, 0, 0, 0), strict=True)):
            continue
        remaining = list(range(8))
        order = []
        for allowed in (1, 2, 3, 0, 0, 0, 0, 0):
            index = next((i for i in remaining if forms[i] in (1, 2) and forms[i] & allowed), None)
            if index is None:
                index = next((i for i in remaining if forms[i] == 0), None)
            if index is None:
                raise RunnerError("训练池的卡牌形态无法装入当前槽位")
            remaining.remove(index)
            order.append(index)
        changes[f"deck{owner}"] = tuple(deck[i] for i in order)
        changes[f"deck{owner}_form_availability"] = tuple(forms[i] for i in order)
    return replace(match, **changes, king_tower_level=16, level_cap=16, minimum_card_level=16)


class _Fl16OfflineBackend:
    """单连接独占一个训练世界；有副作用的请求在断线或超时后绝不重发。"""

    prepare_training_match = staticmethod(prepare_training_match)
    offline_selfplay = True

    def __init__(self, host: str, port: int, timeout: float, *, expected_probe=None, records=None) -> None:
        if host == "localhost":
            host = "127.0.0.1"
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        except ValueError as error:
            raise RunnerError("离线训练只允许本机回环地址上的 ADB 转发") from error
        if type(port) is not int or not 0 < port < 65536 or not math.isfinite(timeout) or timeout <= 0:
            raise RunnerError("训练桥端口或超时无效")
        self._host, self._port, self._timeout = host, port, timeout
        self._expected_probe = expected_probe
        self._records = Path(records) if records else None
        self._record = None
        self._conn = self._reader = None
        self._generation = self._previous = 0
        self._last = None
        self._sha = ""
        self._seed = None
        self._identity = None
        self._client_sha = _sha256(Path(__file__).read_bytes())
        self.training_evidence = {}

    def __enter__(self):
        if self._conn is not None:
            raise RunnerError("训练桥连接不能重复进入")
        try:
            self._conn = socket.create_connection((self._host, self._port), timeout=self._timeout)
            self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._reader = self._conn.makefile("rb")
            end = time.monotonic() + self._timeout
            while self._request("ready").get("ready") is not True:
                if time.monotonic() >= end:
                    raise RunnerError("离线训练引擎未就绪")
                time.sleep(0.2)
            return self
        except OSError as error:
            self._disconnect()
            raise RunnerError(f"无法连接离线训练包的 ADB 本地转发：{error}") from error
        except BaseException:
            self._disconnect()
            raise

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._disconnect()
        else:
            self.close()
        return False

    def _disconnect(self):
        if self._reader is not None:
            self._reader.close()
        if self._conn is not None:
            self._conn.close()
        self._conn = self._reader = None
        self._generation = self._previous = 0
        self._last = None
        self._identity = None
        self._finish_record()

    def _request(self, command: str) -> dict:
        if self._conn is None:
            raise RunnerError("训练桥没有活动连接")
        wire = command.encode("utf-8") + b"\n"
        if len(wire) > _MAX_INPUT or any(char in command for char in "\n\r\0"):
            raise RunnerError("训练桥请求过大或含有非法分隔符")
        op = command.split(" ", 1)[0]
        try:
            self._conn.sendall(wire)
            line = self._reader.readline(_MAX_RESPONSE + 1)
            if not line.endswith(b"\n") or len(line) > _MAX_RESPONSE:
                raise ValueError("响应中断、超长或缺少行结束符")
            data = orjson.loads(line)
            if not isinstance(data, dict) or type(data.get("ok")) is not bool:
                raise ValueError("缺少应答标志")
        except (OSError, ValueError) as error:
            self._disconnect()
            raise RunnerError(f"离线训练桥 {op} 失败，连接已关闭：{error}") from error
        if not data["ok"]:
            raise RunnerError(f"离线训练桥 {op} 被拒绝：{data.get('error', '缺少原因')}")
        return data

    def batch_request(self, command: str) -> bytes:
        """一次读完整个训练批的二进制回复。连接异常时禁用重试，避免重复执行。"""
        if (not self._identity or self._identity.get("batch_v") != 1 or self._generation
                or command.partition(" ")[0] not in ("group", "roll")):
            raise RunnerError("批次训练需要已核验且没有活动单局的新版训练桥")
        header = self._request(command)
        try:
            self.batch_engine_ns = header.get("engine_ns", 0)
            if type(self.batch_engine_ns) is not int or self.batch_engine_ns < 0:
                raise ValueError("引擎计时无效")
            size = header.get("bytes")
            if header.get("batch_v") != 1 or type(size) is not int or not 104 <= size <= 5 * 1024 * 1024:
                raise ValueError("批次包头或长度无效")
            payload = self._reader.read(size)
            if len(payload) != size:
                raise ValueError("批次响应不完整")
            return payload
        except (OSError, ValueError) as error:
            self._disconnect()
            raise RunnerError(f"批次响应失败，连接已关闭：{error}") from error

    def release_batch(self):
        self._request("release")

    def describe(self) -> dict:
        return self._check_files("describe")

    def confirm_identity(self) -> dict:
        # 只有本连接已完成四份文件的全量摘要并持续监视，才可复用。
        if self._identity and self._identity.get("file_watch") is True:
            return self._check_files("confirm")
        return self.describe()

    def _check_files(self, command: str) -> dict:
        if _sha256(Path(__file__).read_bytes()) != self._client_sha:
            raise RunnerError("Python 训练桥在运行期间发生变化")
        actual = _identity(self._request(command), self._client_sha, self._expected_probe)
        if self._identity is not None and self._identity != actual:
            raise RunnerError("训练桥运行时指纹发生变化")
        self._identity = actual
        return copy.deepcopy(actual)

    @staticmethod
    def _fixture(match) -> str:
        return _encode(_match_payload(match))

    def _log(self, kind, **values):
        if self._record is not None:
            row = {"type": kind, **values}
            if kind == "state":
                self._record.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
            else:
                self._record.write((_encode(row) + "\n").encode("utf-8"))

    def _finish_record(self):
        if self._record is not None:
            self._record.close()
            self._record = None

    def record_decision(self, tick, rows, executed, rejected):
        """在原生推进后记录本次 PPO 输入的动作、行为得分和实际奖励。"""
        if self._record is None:
            return
        actions = [{key: getattr(row.actions, key)[0].tolist() for key in (
            "gate", "micro_action_count", "candidate_index", "candidate_uid", "target_cell", "delay_offset_bin",
        )} for row in rows]
        self._log("decision", tick=tick, next_tick=self._last["tick"], actions=actions,
                  rewards=[row.reward for row in rows], values=[row.value for row in rows],
                  log_probs=[row.log_prob for row in rows], executed=list(map(len, executed)),
                  rejected=list(map(len, rejected)))

    def _end_match(self):
        if self._generation:
            try:
                reply = self._request(f"close {self._generation}")
                if _integer(reply.get("generation"), "generation") != self._generation:
                    raise RunnerError("关闭了错误的对局")
            finally:
                self._finish_record()
                self._generation = 0
                self._last = None

    def create_match(self, match):
        if self._identity is None:
            self.describe()
        fixture = self._fixture(match)
        config = json.loads(fixture)
        self._end_match()
        self._seed = config["rndSeed"]
        self._sha = _sha256(fixture.encode("utf-8"))
        data = self._request("configure " + fixture)
        generation = _integer(data.get("generation"), "generation")
        if generation <= self._previous:
            raise RunnerError("训练桥重复使用旧局代号")
        self._generation = self._previous = generation
        self.training_evidence = {"generation": generation, "seed": self._seed, "match_sha256": self._sha}
        if self._records is not None:
            self._records.mkdir(parents=True, exist_ok=True)
            path = self._records.resolve() / f"{self._seed}-{uuid.uuid4().hex[:12]}.jsonl.gz"
            self._record = gzip.open(path, "xb", compresslevel=1)
            self.training_evidence["trace"] = str(path)
            self._log("configure", match=config, identity=self._identity, **self.training_evidence)
        raw = self._frame(data, 0, 0)
        for owner, player in enumerate(raw["players"]):
            expected = config["battle"][f"deck{owner}"]["sp"]
            actual = player["deck"]
            if (player.get("accountId") != owner + 1 or len(actual) != 8
                    or any(card["deckSlot"] != index or card["cardId"] != row["d"]
                           or ("l" in row and row["l"] != card.get("levelIndex"))
                           for index, (row, card) in enumerate(zip(expected, actual, strict=True)))):
                raise RunnerError(f"阵营 {owner} 的实际身份、牌序或等级与请求不一致")
        if raw["finalized"] or raw["queuedCommands"] != 0 or raw["crownsRaw"] != [0, 0]:
            raise RunnerError("新局已终结或命令队列非空")
        self._last = raw
        return self.observe()

    def _frame(self, data, minimum, maximum):
        raw = data.get("ordinary")
        if (not isinstance(raw, dict) or raw.get("ok") is not True or data.get("atomic") is not True
                or data.get("schema") != "native-normal-tick-capture.v1"
                or data.get("matchSha256") != self._sha or _integer(data.get("rndSeed"), "rndSeed") != self._seed
                or _integer(data.get("generation"), "generation") != self._generation
                or _integer(raw.get("generation"), "generation") != self._generation
                or _integer(raw.get("stateEpoch"), "stateEpoch") != self._generation):
            raise RunnerError("原子帧的局号、种子或对局摘要不一致")
        tick = _integer(raw.get("tick"), "tick")
        end = raw.get("finalized")
        if (type(end) is not bool or raw.get("ended") is not end or _integer(data.get("tick"), "tick") != tick
                or _integer(raw.get("steps"), "steps") != tick
                or not minimum <= tick <= maximum or (tick != maximum and not end)):
            raise RunnerError(f"原生拍号或终局证据冲突，期望 {maximum}，实测 {tick}")
        objects, players = raw.get("objects"), raw.get("players")
        crowns = raw.get("crownsRaw")
        if (raw.get("truncated") is not False or not isinstance(objects, list) or not objects
                or _integer(raw.get("returned"), "returned") != len(objects)
                or _integer(raw.get("count"), "count") != len(objects)
                or _integer(raw.get("queuedCommands"), "queuedCommands") < 0
                or any(not isinstance(obj, dict) or _integer(obj.get("slot"), "slot") != index
                       for index, obj in enumerate(objects))
                or not isinstance(crowns, list) or len(crowns) != 2
                or any(type(n) is not int or not 0 <= n <= 3 for n in crowns)
                or not isinstance(players, list) or len(players) != 2
                or any(not isinstance(p, dict) or _integer(p.get("owner"), "owner") != o
                       or _integer(p.get("accountId"), "accountId") != o + 1 or p.get("crownsRaw") != crowns[o]
                       or not 0 <= _integer(p.get("elixirRaw"), "elixirRaw") <= 100000
                       or p.get("elixir") != p["elixirRaw"] / 10000
                       or not isinstance(p.get("deck"), list) or len(p["deck"]) != 8
                       or not isinstance(p.get("hand"), list) or not isinstance(p.get("cycle"), list)
                       for o, p in enumerate(players))):
            raise RunnerError("双侧内存观测不完整或实体槽号不连续")
        if end:
            result = _integer(raw.get("worldResultRaw"), "worldResultRaw")
            if (result not in (-1, 0, 1) or _integer(raw.get("worldResult"), "worldResult") != result
                    or "winner" not in raw
                    or (raw["winner"] is not None if result == -1 else _integer(raw["winner"], "winner") != result)):
                raise RunnerError("终局胜负字段冲突")
        elif raw.get("winner", False) is not None or raw.get("worldResult", False) is not None:
            raise RunnerError("未终局时出现了胜负结果")
        self._log("state", frame=data)
        return raw

    def observe(self) -> dict:
        if self._last is None:
            raise RunnerError("尚无已核实的训练帧")
        # 原子帧全为桥返回的 JSON 基本类型，调用方仍各自持有独立的可修改副本。
        return orjson.loads(orjson.dumps(self._last))

    def observe_atomic(self):
        raw = self.observe()
        return SimpleNamespace(ordinary=raw, snapshot=_training_snapshot(raw, self._generation))

    def _tick(self) -> int:
        if self._last is None or self._last["finalized"]:
            raise RunnerError("没有可推进的训练局")
        return self._last["tick"]

    def step(self, ticks: int):
        now = self._tick()
        if not 1 <= _integer(ticks, "ticks") <= 7200 - now:
            raise RunnerError("推进拍数越界")
        self._last = None
        frame = self._request(f"step {self._generation} {now} {ticks}")
        self._last = self._frame(frame, now + 1, now + ticks)

    def _due(self, execute_tick, execute_in_ticks, clamp_late=False):
        if execute_tick is not None and execute_in_ticks is not None:
            raise ValueError("只能设置绝对执行拍或相对执行拍中的一项")
        now = self._tick()
        if execute_tick is None:
            return now + (1 if execute_in_ticks is None else _integer(execute_in_ticks, "execute_in_ticks"))
        due = _integer(execute_tick, "execute_tick")
        return max(now + 1, due) if clamp_late else due

    def queue_hand_action_at(self, action, execute_tick=None, execute_in_ticks=None, clamp_late=False):
        return self._action_at(action, self._due(execute_tick, execute_in_ticks, clamp_late), False)

    def queue_ability_action_at(self, action, execute_tick=None, execute_in_ticks=None, check_ready=True):
        return self._action_at(action, self._due(execute_tick, execute_in_ticks), True, check_ready=check_ready)

    def _action_at(self, action, due, ability, *, check_ready=True):
        now = self._tick()
        owner = _integer(action.owner, "owner")
        if owner not in (0, 1) or not now < due <= now + 40:
            raise RunnerError("训练动作阵营或执行拍无效")
        if ability:
            index = _integer(action.object_index, "object_index")
            secondary = _integer(action.secondary_index, "secondary_index")
            if (index != NATIVE_OBJECT_ID_ENTITY_KEY_TAG and index < 0) or secondary < 0:
                raise RunnerError("技能实体索引无效")
            snapshot = self.observe_atomic().snapshot
            members = [obj for obj in snapshot.objects if obj is not None and obj.owner == owner and (
                obj.native_object_id == secondary if index == NATIVE_OBJECT_ID_ENTITY_KEY_TAG
                else (obj.object_index, obj.secondary_index) == (index, secondary))]
            options = [item for item in snapshot.players[owner].ability_runtime or ()
                       if len(members) == 1 and item.champion_entity_keys == (members[0].entity_key,)]
            if len(options) != 1:
                raise RunnerError("技能没有唯一的同阵营施法实体")
            controller = options[0]
            spec = _ability_specs()[controller.action_data_name]
            if check_ready and (not controller.available or controller.remaining_cooldown_ms
                                or controller.remaining_charges_raw == 0
                                or self._last["players"][owner]["elixir"] < spec.elixir_cost):
                raise RunnerError("冠军技能未就绪")
            fields = (-1, 0, 0, 0, 1, index, secondary)
        else:
            slot = _integer(action.hand_index, "hand_index")
            if (not 0 <= slot < 4 or not 0 <= _integer(action.x, "x") < 18000
                    or not 0 <= _integer(action.y, "y") < 32000):
                raise RunnerError("出牌槽位或坐标越界")
            cards = [c for c in self._last["players"][owner]["hand"] if c["handIndex"] == slot]
            if len(cards) != 1:
                raise RunnerError("手牌槽位缺失或重复")
            card = cards[0]
            desc = decode_native_card_parameter(card["cardParameter"], expected_deck_slot=card["deckSlot"],
                                                expected_cost=card["cost"])
            fields = (slot, card["cardId"], action.x, action.y, 0, 0, 0)
        wire = " ".join(str(_integer(v, "action")) for v in fields)
        reply = self._request(f"action {self._generation} {now} {owner} {due} {wire}")
        expected = dict(generation=self._generation, owner=owner, queuedTick=now, executeTick=due)
        if not ability:
            expected.update({k: card[k] for k in ("cardId", "commandCardId", "cardParameter", "deckSlot", "cost")})
            expected["formCode"] = desc.form_code
        if reply.get("async") is not True or any(
                type(reply.get(key)) is not int or reply[key] != value for key, value in expected.items()):
            self._last = None
            raise RunnerError("原生动作回执与请求拍、阵营或手牌不一致")
        self._log("action", fields=fields, receipt=reply)
        return reply

    def verify_training_result(self):
        if self._last is None or not self._last["finalized"]:
            return False
        tick = self._last["tick"]
        status = self._request(f"status {self._generation} {tick}")
        if (status.get("finalized") is not True or status.get("matchSha256") != self._sha
                or _integer(status.get("generation"), "generation") != self._generation
                or _integer(status.get("tick"), "tick") != tick
                or _integer(status.get("worldResultRaw"), "worldResultRaw") != self._last["worldResultRaw"]):
            raise RunnerError("当前引擎终局与末帧不符")
        check = self._frame(self._request(f"observe {self._generation} {tick}"), tick, tick)
        if check != self._last:
            raise RunnerError("重复读取同一终局拍得到不同内存帧")
        self.training_evidence.update(terminal_tick=tick, result_raw=check["worldResultRaw"], crowns=check["crownsRaw"])
        self._log("verified", status=status)
        self._finish_record()
        if "trace" in self.training_evidence:
            with Path(self.training_evidence["trace"]).open("rb") as stream:
                self.training_evidence["trace_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        return True

    def close(self):
        try:
            self._end_match()
        finally:
            self._disconnect()


def fl16_backend():
    """只使用已转发到本机回环的独立离线包。不会安装应用或启动设备。"""
    return _Fl16OfflineBackend(
        os.environ.get("FL16_PPO_HOST", "127.0.0.1"), int(os.environ.get("FL16_PPO_PORT", "26790")),
        float(os.environ.get("FL16_PPO_TIMEOUT", "45")), expected_probe=os.environ.get("FL16_PPO_PROBE_SHA256"),
        records=os.environ.get("FL16_PPO_RECORDS"),
    )
