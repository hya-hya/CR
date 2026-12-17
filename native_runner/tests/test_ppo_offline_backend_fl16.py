"""仅用结构化应答检验协议的拒绝条件，实际训练另走独立的原生引擎。"""

from __future__ import annotations

from copy import deepcopy
import gzip
import hashlib
import json
import socket

import pytest

from fl_royale.tools.engine_profiles import V16
from native_runner.match_factory import MatchConfig
from native_runner.native_types import HandAction, RunnerError
from native_runner.training.v4 import offline_backend_fl16 as fl
from native_runner.training.v4.offline_backend import open_offline_backend


def _identity():
    return {
        "ok": True, "service": "fl16-ppo-bridge", "version": 2, "protocol": "cr-offline-ppo-v1",
        "package": fl.PACKAGE, "engine_version": "16.635.1", "abi": "arm64-v8a",
        "engine_sha256": V16.libg_sha256, "content_sha256": V16.scdb_sha256,
        "probe_sha256": "a" * 64, "fingerprint_sha256": fl.RUNTIME_FINGERPRINT,
        "offline_only": True, "synchronous_steps": True, "owners": [0, 1],
    }


def _match():
    return fl.prepare_training_match(MatchConfig(seed=7, location=15000000))


class _Transport:
    def __init__(self):
        self.sent = []
        self.closed = False
        self.replies = []

    def makefile(self, mode):
        assert mode == "rb"
        return self

    def setsockopt(self, *args):
        pass

    def sendall(self, data):
        self.sent.append(data.decode("utf-8").removesuffix("\n"))

    def readline(self, size):
        answer = self.replies.pop(0)
        if isinstance(answer, bytes):
            return answer[:size]
        return (fl._encode(answer) + "\n").encode()[:size]

    def close(self):
        self.closed = True


@pytest.fixture
def transport(monkeypatch):
    bridge = _Transport()
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: bridge)
    monkeypatch.setenv("FL16_PPO_PROBE_SHA256", "a" * 64)
    for key in ("FL16_PPO_RECORDS", "FL16_PPO_HOST", "FL16_PPO_TIMEOUT", "FL16_PPO_PORT"):
        monkeypatch.delenv(key, raising=False)
    bridge.replies += [{"ok": True, "ready": True}, _identity()]
    return bridge


def _frame(tick, generation=1, *, end=False):
    fixture = fl._match_payload(_match())
    players = []
    for owner in (0, 1):
        deck = [{"deckSlot": i, "cardId": card["d"], "levelIndex": card["l"]}
                for i, card in enumerate(fixture["battle"][f"deck{owner}"]["sp"])]
        card = deck[0]["cardId"]
        hand = [{"handIndex": 0, "deckSlot": 0, "cardId": card, "commandCardId": card,
                 "cost": 3, "cardParameter": (3 << 28) | (1 << 22)}]
        players.append({"owner": owner, "accountId": owner + 1, "deck": deck, "hand": hand, "cycle": [],
                        "crownsRaw": 0, "elixirRaw": 60000, "elixir": 6.0, "abilityRuntime": []})
    raw = {"ok": True, "tick": tick, "steps": tick, "generation": generation, "stateEpoch": generation,
           "queuedCommands": 0, "players": players, "count": 1, "returned": 1, "truncated": False,
           "objects": [{"slot": 0, "null": True}], "worldResultRaw": 0, "crownsRaw": [0, 0],
           "ended": end, "finalized": end, "winner": 0 if end else None, "worldResult": 0 if end else None}
    return {"ok": True, "tick": tick, "generation": generation, "ordinary": raw, "atomic": True,
            "schema": "native-normal-tick-capture.v1", "rndSeed": 7,
            "matchSha256": hashlib.sha256(fl._encode(fixture).encode()).hexdigest()}


def _receipt():
    card = _frame(0)["ordinary"]["players"][0]["hand"][0]
    return {"ok": True, "async": True, "executeTick": 131, "queuedTick": 130,
            "owner": 0, "generation": 1, "formCode": 0, **card}


def test_factory_requires_live_identity_and_pins_measured_values(transport):
    with pytest.raises(RunnerError, match="活动连接"):
        fl.fl16_backend().describe()
    with open_offline_backend(fl.FACTORY) as backend:
        identity = backend.identity
        for key in ("protocol", "engine_version", "abi", "content_sha256", "engine_sha256", "fingerprint_sha256",
                    "probe_sha256", "offline_only", "synchronous_steps", "owners"):
            assert identity[key] == _identity()[key]
        assert len(identity["backend_sha256"]) == len(identity["client_sha256"]) == len(identity["sha256"]) == 64
    assert transport.closed and transport.sent == ["ready", "describe"]


@pytest.mark.parametrize(("key", "value"), [
    ("probe_sha256", "f" * 64), ("fingerprint_sha256", "0" * 64), ("package", "com.firstlight.offline"),
    ("engine_sha256", None), ("content_sha256", "0" * 64), ("synchronous_steps", 1),
    ("owners", [False, True]), ("offline_only", False), ("version", 1), ("abi", "x86_64"),
])
def test_device_or_digest_mismatch_fails_before_configure(transport, key, value):
    transport.replies[-1][key] = value
    with pytest.raises(RunnerError), open_offline_backend(fl.FACTORY):
        pytest.fail("设备身份不匹配")
    assert transport.closed and transport.sent == ["ready", "describe"]


@pytest.mark.parametrize(("host", "port", "timeout"), [
    ("192.0.2.12", 1, 1), ("example.com", 2, 1), ("127.0.0.1", 65536, 1), ("::1", 1, float("nan")),
])
def test_accept_only_bounded_loopback(host, port, timeout):
    with pytest.raises(RunnerError):
        fl._Fl16OfflineBackend(host, port, timeout)


def test_fl16_fixture_keeps_empty_streams_owner_decks_and_rarity_indices():
    match = _match()
    payload = json.loads(fl.fl16_backend()._fixture(match))
    assert payload["cmd"] == payload["evt"] == []
    assert payload["rndSeed"] == 7
    for owner in (0, 1):
        deck = payload["battle"][f"deck{owner}"]
        assert [entry["d"] for entry in deck["sp"]] == list(getattr(match, f"deck{owner}"))
        assert [entry["l"] for entry in deck["sp"]] == [15, 15, 15, 15, 13, 13, 13, 13]
        assert deck["sc"][0]["l"] == 15
        assert payload["battle"]["hbd"][owner]["kt"] == 16
    assert payload["battle"]["lvlcap"] == payload["battle"]["cardlvlmin"] == 16


def test_hero_and_evolution_move_with_their_cards():
    deck = (26000001, 26000010, 26000005, 28000001, 26000072, 26000003, 26000014, 26000018)
    raw = MatchConfig(deck0=deck, deck0_form_availability=(0, 1, 0, 0, 2, 0, 0, 0))
    prepared = fl.prepare_training_match(raw)
    assert prepared.deck0[:2] == (26000010, 26000072)
    assert prepared.deck0_form_availability == (1, 2, 0, 0, 0, 0, 0, 0)
    assert set(prepared.deck0) == set(deck) and raw.deck0 == deck
    fixture = fl._match_payload(prepared)["battle"]["deck0"]
    assert fixture["sp"][1] == {"d": 26000072, "el": 2, "l": 5}
    assert fixture["cf"]["ArcherQueen"] == 2


@pytest.mark.parametrize("invalid", ["cmd", "evt", "duplicate", "level", "owner", "shape", "seed"])
def test_invalid_inputs_fail_before_sending(invalid):
    fixture = fl._match_payload(_match())
    if invalid in ("cmd", "evt"):
        del fixture[invalid]
    elif invalid == "duplicate":
        fixture["battle"]["deck0"]["sp"][1]["d"] = fixture["battle"]["deck0"]["sp"][0]["d"]
    elif invalid == "level":
        fixture["battle"]["deck0"]["sp"][0]["l"] = 16
    elif invalid == "owner":
        fixture["battle"]["avatar1"]["accountID.lo"] = 1
    elif invalid == "shape":
        fixture["battle"]["deck1"]["sp"][3]["el"] = 2
    else:
        fixture["rndSeed"] = True
    with pytest.raises(RunnerError):
        fl._match_payload(fixture)


def test_original_configuration_action_and_terminal_are_bound(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("FL16_PPO_RECORDS", str(tmp_path))
    terminal = _frame(132, end=True)
    status = {"ok": True, "generation": 1, "tick": 132, "finalized": True,
              "worldResultRaw": 0, "matchSha256": terminal["matchSha256"]}
    transport.replies += [_identity(), _frame(0), _frame(130), _receipt(), terminal, _identity(), status, terminal,
                          _identity(), {"ok": True, "generation": 1}]
    with open_offline_backend(fl.FACTORY) as backend:
        before = backend.create_match(_match())
        assert before["tick"] == 0
        before["players"].clear()
        assert len(backend.observe()["players"]) == 2
        backend.step(130)
        with pytest.raises(RunnerError):
            backend.queue_hand_action_at(HandAction(0, 0, -1, 9000))
        with pytest.raises(RunnerError):
            backend.queue_hand_action_at(HandAction(1, 3, 4500, 9000))
        assert backend.queue_hand_action_at(HandAction(0, 0, 4500, 9000)) == _receipt()
        backend.step(5)
        assert backend.observe()["tick"] == 132
        with pytest.raises(RunnerError, match="没有可推进"):
            backend.step(1)
        backend.verify_training_result()
        assert backend.training_evidence["terminal_tick"] == 132
    assert transport.sent[3] == "configure " + fl._encode(fl._match_payload(_match()))
    assert transport.sent[5] == "action 1 130 0 131 0 26000000 4500 9000 0 0 0"
    assert transport.sent[-4:] == ["status 1 132", "observe 1 132", "describe", "close 1"]
    path, = tmp_path.glob("*.jsonl.gz")
    assert backend.training_evidence["trace_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert [row["type"] for row in rows] == ["configure", "state", "state", "action", "state", "state", "verified"]
    assert rows[4] == rows[5]


@pytest.mark.parametrize(("scope", "key", "value"), [
    ("frame", "generation", 2), ("frame", "matchSha256", "0" * 64), ("frame", "atomic", False),
    ("frame", "rndSeed", 8), ("frame", "tick", 131), ("raw", "stateEpoch", False),
    ("raw", "tick", 129), ("raw", "winner", 1), ("raw", "ended", True), ("raw", "truncated", True),
    ("raw", "objects", [{"slot": 1}]), ("raw", "players", []), ("player", "accountId", 2),
    ("player", "elixirRaw", 59999), ("player", "hand", None), ("player", "deck", []),
])
def test_stale_contradictory_or_partial_frame_cannot_be_reused(transport, scope, key, value):
    invalid = _frame(130)
    scopes = {"frame": invalid, "raw": invalid["ordinary"], "player": invalid["ordinary"]["players"][0]}
    scopes[scope][key] = value
    transport.replies += [_frame(0), invalid, {"ok": True, "generation": 1}]
    with fl.fl16_backend() as backend:
        backend.create_match(_match())
        with pytest.raises(RunnerError):
            backend.step(130)
        with pytest.raises(RunnerError, match="尚无已核实"):
            backend.observe()
        assert not backend.verify_training_result()


def test_generation_cannot_repeat_across_matches(transport):
    transport.replies += [_frame(0), {"ok": True, "generation": 1}, _frame(0)]
    with pytest.raises(RunnerError, match="旧局代号"), fl.fl16_backend() as backend:
        backend.create_match(_match())
        backend.create_match(_match())
    assert transport.closed and transport.sent[-2] == "close 1"


@pytest.mark.parametrize("key", ["cardId", "levelIndex", "deckSlot"])
def test_configure_rechecks_loaded_deck(transport, key):
    raw = _frame(0)
    raw["ordinary"]["players"][0]["deck"][0][key] += 1
    transport.replies.append(raw)
    with pytest.raises(RunnerError, match="牌序或等级"), fl.fl16_backend() as backend:
        backend.create_match(_match())


@pytest.mark.parametrize("change", [{"owner": 1}, {"queuedTick": 129}, {"formCode": 1}, {"generation": True},
                                    {"cardParameter": 12}, {"async": False}])
def test_inconsistent_receipt_invalidates_decision(transport, change):
    transport.replies += [_frame(0), _frame(130), {**_receipt(), **change}, {"ok": True, "generation": 1}]
    with fl.fl16_backend() as backend:
        backend.create_match(_match())
        backend.step(130)
        with pytest.raises(RunnerError, match="动作回执"):
            backend.queue_hand_action_at(HandAction(0, 0, 4500, 9000))
        with pytest.raises(RunnerError, match="没有可推进"):
            backend.step(1)
    assert len([cmd for cmd in transport.sent if cmd.startswith("action ")]) == 1


@pytest.mark.parametrize("broken", [b"", b"{}", b'{"ok":true,"ignored":NaN}\n', b"x" * (1024 * 1024 + 2)])
def test_no_retry_after_uncertain_action(transport, broken):
    transport.replies += [_frame(0), _frame(130), broken]
    with pytest.raises(RunnerError, match="连接已关闭"), fl.fl16_backend() as backend:
        backend.create_match(_match())
        backend.step(130)
        backend.queue_hand_action_at(HandAction(0, 0, 4500, 9000))
    assert transport.closed and len([cmd for cmd in transport.sent if cmd.startswith("action ")]) == 1


def test_repeated_terminal_read_must_be_identical(transport):
    terminal = _frame(130, end=True)
    changed = deepcopy(terminal)
    changed["ordinary"]["players"][0].update(elixirRaw=61000, elixir=6.1)
    status = {"ok": True, "generation": 1, "tick": 130, "finalized": True,
              "worldResultRaw": 0, "matchSha256": terminal["matchSha256"]}
    transport.replies += [_frame(0), terminal, status, changed]
    with pytest.raises(RunnerError, match="同一终局拍"), fl.fl16_backend() as backend:
        backend.create_match(_match())
        backend.step(130)
        backend.verify_training_result()


def _champion_state(charges=1, button=2):
    data = _frame(210)
    ordinary = data["ordinary"]
    ordinary["objects"] = [
        {"slot": 0, "nativeObjectId": 1, "owner": 0, "cardId": -1, "dataGlobalId": 35000000, "x": 9000, "y": 3000},
        {"slot": 1, "nativeObjectId": 7, "owner": 0, "cardId": 26000072, "dataGlobalId": 34000093,
         "x": 3500, "y": 7200, "hp": 1599, "maxHp": 1599},
    ]
    ordinary["count"] = ordinary["returned"] = 2
    ordinary["players"][0]["abilityRuntime"] = [{
        "controllerSlot": 1, "actionDataGlobalId": 1171272209, "actionDataName": "ArcherQueenRapid",
        "selectedCharacterDataGlobalId": 34000093, "remainingCooldownMs": 0, "configuredCooldownMs": 0,
        "remainingChargesRaw": charges, "elixirCost": 1, "buttonState": button, "championObjectIds": [7],
    }]
    return data


def test_champion_bound_to_native_owner_charges_and_elixir(transport):
    from native_runner.native_types import AbilityAction

    frame = _champion_state()
    used = _champion_state(0, 6)
    used["tick"] = used["ordinary"]["tick"] = used["ordinary"]["steps"] = 215
    transport.replies += [_frame(0), frame,
                          {"ok": True, "async": True, "executeTick": 211, "queuedTick": 210,
                           "owner": 0, "generation": 1}, used, {"ok": True, "generation": 1}]
    with fl.fl16_backend() as backend:
        backend.create_match(_match())
        backend.step(210)
        ready, = backend.observe_atomic().snapshot.players[0].ability_runtime
        assert ready.available and ready.remaining_charges_raw == 1 and ready.max_charges == 1
        with pytest.raises(RunnerError, match="施法实体"):
            backend.queue_ability_action_at(AbilityAction(1, -2, 7))
        backend.queue_ability_action_at(AbilityAction(0, -2, 7))
        backend.step(5)
        with pytest.raises(RunnerError, match="未就绪"):
            backend.queue_ability_action_at(AbilityAction(0, -2, 7))
    assert [c for c in transport.sent if c.startswith("action ")] == ["action 1 210 0 211 -1 0 0 0 1 -2 7"]


@pytest.mark.parametrize(("field", "value"), [
    ("actionDataName", "未知技能"), ("configuredCooldownMs", 3000), ("elixirCost", 2),
])
def test_unknown_ability_does_not_produce_a_ready_action(field, value):
    raw = _champion_state()["ordinary"]
    raw["players"][0]["abilityRuntime"][0][field] = value
    assert fl._training_snapshot(raw, 1).players[0].ability_runtime is None


@pytest.mark.parametrize("watch", [True, False, None])
def test_repeated_checks_require_active_file_watch(transport, watch):
    remote = transport.replies[-1]
    if watch is not None:
        remote["file_watch"] = watch
    transport.replies.extend([deepcopy(remote), deepcopy(remote), dict(remote, content_sha256="f" * 64)])
    with open_offline_backend(fl.FACTORY) as backend:
        backend._verify_identity()
        backend._verify_identity(full=True)
        assert transport.sent == ["ready", "describe", "confirm" if watch else "describe", "describe"]
        with pytest.raises(RunnerError, match="指纹"):
            backend._verify_identity()
