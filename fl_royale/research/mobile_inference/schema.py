"""用真实原版 V4 张量接口和本次模型的循环状态生成安卓端上推理 ABI。"""
from __future__ import annotations

import dataclasses
import hashlib
from types import SimpleNamespace

import torch

OUTPUTS = ("gate", "micro_action_count", "candidate_index", "candidate_uid", "target_cell",
           "delay_offset_bin", "next_hidden", "next_cell")
HOG26_DECK = (26000021, 26000014, 26000038, 26000030, 26000010, 27000000, 28000000, 28000011)


class _RepresentativeNative:
    """原版 obsFeedJSON + RichTelemetrySnapshot 同构单拍基准源，专用于导出 ONNX 图签名。"""
    public_card_play_events_from_combat_ring = False

    def __init__(self):
        from native_runner.card_specs import build_card_catalog
        from native_runner.native_types import FIRST_PLAYABLE_TICK

        costs = {spec.card_id: int(spec.elixir_cost or 0) for spec in build_card_catalog().specs}
        players = []
        for owner in (0, 1):
            deck_rows = [{"cardId": cid, "deckSlot": slot, "level": 11} for slot, cid in enumerate(HOG26_DECK)]
            hand_rows = []
            for slot in range(4):
                cid = HOG26_DECK[slot]
                cost = costs[cid]
                hand_rows.append({
                    "handIndex": slot,
                    "cardId": cid,
                    "commandCardId": cid,
                    "deckSlot": slot,
                    "cost": cost,
                    "cardParameter": (cost << 28) | ((slot + 1) << 22),
                })
            cycle_rows = [{"cardId": HOG26_DECK[4 + i], "deckSlot": 4 + i, "cycleIndex": i} for i in range(4)]
            players.append({
                "owner": owner,
                "elixirRaw": 70000,
                "elixir": 7.0,
                "deck": deck_rows,
                "hand": hand_rows,
                "cycle": cycle_rows,
                "nextCard": {"deckSlot": 4, "cardId": HOG26_DECK[4]},
            })
        towers = (
            (0, "king", 9000, 3000, 4824),
            (0, "left", 3500, 6500, 3052),
            (0, "right", 14500, 6500, 3052),
            (1, "king", 9000, 29000, 4824),
            (1, "left", 3500, 25500, 3052),
            (1, "right", 14500, 25500, 3052),
        )
        objects = [
            {
                "slot": idx,
                "nativeObjectId": 5_000_000 + idx,
                "objectIndex": 100 + idx,
                "secondaryIndex": 0,
                "owner": owner,
                "cardId": -1,
                "kind": kind,
                "x": x,
                "y": y,
                "targetX": x,
                "targetY": y,
                "hp": hp,
                "maxHp": hp,
            }
            for idx, (owner, kind, x, y, hp) in enumerate(towers)
        ]
        self.raw = {
            "ok": True,
            "source": "fl_royale.native_schema",
            "tick": FIRST_PLAYABLE_TICK,
            "generation": 1,
            "stateEpoch": 1,
            "tickStable": True,
            "rndSeed": 1,
            "finalized": False,
            "winner": None,
            "crownsRaw": [0, 0],
            "count": len(objects),
            "returned": len(objects),
            "truncated": False,
            "objects": objects,
            "players": players,
        }

    def create_match(self, match):
        return self.raw

    def create_native_match(self, match):
        return self.raw

    def observe(self):
        return self.raw

    def observe_atomic(self):
        from native_runner.rich_synth import synth_rich_snapshot

        return SimpleNamespace(ordinary=self.raw, snapshot=synth_rich_snapshot(self.raw, 1))

    def close_transport(self):
        pass


def representative_batch():
    from fl_royale.duel_policy import DuelPolicy
    from native_runner.battle_env import BattleEnvV1
    from native_runner.match_factory import MatchConfig
    from native_runner.training.v4.factory import production_semantic_bundle
    from native_runner.training.v4.policy_session import _fixed_cuda_graph_batch_v4

    native = _RepresentativeNative()
    bundle = production_semantic_bundle()
    ruleset_id = hashlib.sha256(b"fl-royale.native-ort-abi.v2").hexdigest()
    env = BattleEnvV1(
        native=native,
        ruleset_id=ruleset_id,
        card_catalog=bundle.native_card_catalog,
        semantic_subset_contract=bundle.semantic_subset_contract,
        include_native_digest=False,
    )
    policy = None
    try:
        observations, _ = env.reset(
            match_config=MatchConfig(
                deck0=HOG26_DECK,
                deck1=HOG26_DECK,
                seed=1,
                location=15000000,
                level_cap=11,
                minimum_card_level=11,
                king_tower_level=11,
            ),
            options={"decision_ticks": 5, "event_driven_decisions": False, "render_mode": "native-render"},
        )
        policy = DuelPolicy(env, observations, 1)
        return _fixed_cuda_graph_batch_v4(policy.tensorizer.tensorize(policy.observation))
    finally:
        if policy is not None:
            policy.close()
        env.close()


def named_tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix, value.to(torch.uint8) if value.dtype == torch.bool else value
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            name = f"{prefix}.{field.name}" if prefix else field.name
            yield from named_tensors(getattr(value, field.name), name)
    else:
        raise TypeError(type(value))


def inputs_for(batch, state):
    fields = list(named_tensors(batch))
    if len(fields) != 89:
        raise ValueError(f"观测字段数量已变更，需同步安卓张量接口，实际 {len(fields)}")
    fields.extend((
        ("hidden", state.hidden),
        ("cell", state.cell),
        ("episode_start", torch.ones(1, dtype=torch.uint8)),
        ("uniforms", torch.full((1, 8), -1.0)),
    ))
    return fields


def spec(fields):
    return [
        {
            "index": index,
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "bytes": tensor.element_size() * tensor.numel(),
        }
        for index, (name, tensor) in enumerate(fields)
    ]


def abi(inputs, outputs):
    schema = {
        "contract": "fl-royale.ort-v4.v2",
        "inputs": spec(inputs),
        "outputs": spec(zip(OUTPUTS, outputs, strict=True)),
    }
    binding = {"format": "fl-royale.ort-binding.v2"}
    for kind in ("inputs", "outputs"):
        binding[kind] = [
            {
                "index": item["index"],
                "schema_name": item["name"],
                "onnx_name": f"{kind}_{item['index']}",
                "dtype": item["dtype"],
                "shape": item["shape"],
            }
            for item in schema[kind]
        ]
    return schema, binding
