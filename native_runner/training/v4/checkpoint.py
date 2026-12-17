"""Actor-critic checkpoint contract shared by V4 IL and PPO."""

from __future__ import annotations

from dataclasses import MISSING, asdict, fields
from pathlib import Path
from typing import Any, Mapping
import uuid

import torch

from .config import ModelConfigV4, UNIVERSAL_ACTION_VERSION, UNIVERSAL_OBSERVATION_VERSION, UNIVERSAL_POLICY_VERSION
from .model import UniversalCardPolicyV4


CHECKPOINT_SCHEMA_V4 = "universal-card-actor-critic-checkpoint.v4"


def model_config_from_checkpoint_payload(payload: Mapping[str, Any]) -> ModelConfigV4:
    """从 checkpoint 契约还原 ModelConfigV4，历史缺失字段回落到 dataclass 默认值。"""
    if not isinstance(payload, Mapping) or payload.get("schema") != CHECKPOINT_SCHEMA_V4:
        raise ValueError("unsupported V4 actor-critic checkpoint")
    contract = payload.get("contract")
    raw_cfg = contract.get("model_config") if isinstance(contract, Mapping) else None
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("checkpoint model/catalog contract does not match")
    known = {item.name: item for item in fields(ModelConfigV4)}
    unknown = set(raw_cfg) - set(known)
    if unknown:
        raise ValueError(f"checkpoint model_config contains unsupported fields: {sorted(unknown)}")
    resolved: dict[str, Any] = {}
    for name, item in known.items():
        if name in raw_cfg:
            value = raw_cfg[name]
            if name == "delay_offset_ms" and isinstance(value, list):
                value = tuple(value)
            resolved[name] = value
        elif item.default is not MISSING:
            resolved[name] = item.default
        else:
            raise ValueError(f"checkpoint model_config missing required field: {name}")
    return ModelConfigV4(**resolved)


def load_checkpoint_model_config(path: str | Path) -> ModelConfigV4:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return model_config_from_checkpoint_payload(payload)


def _catalog_ids(model: UniversalCardPolicyV4) -> dict[str, str]:
    return {
        "card": model.catalog.catalog_id,
        "ability": model.ability_catalog.catalog_id,
        "entity_archetype": model.entity_archetype_catalog.catalog_id,
        "effect": model.effect_catalog.catalog_id,
        "mechanic_profile": model.mechanic_profile_catalog.catalog_id,
    }


def checkpoint_contract(model: UniversalCardPolicyV4) -> dict[str, Any]:
    """Return architecture/data identities without changing the model."""

    return {
        "policy_version": UNIVERSAL_POLICY_VERSION,
        "observation_version": UNIVERSAL_OBSERVATION_VERSION,
        "action_version": UNIVERSAL_ACTION_VERSION,
        "model_config": asdict(model.config),
        "catalog_ids": _catalog_ids(model),
    }


def save_actor_critic_checkpoint(
    path: str | Path,
    model: UniversalCardPolicyV4,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    grad_scaler: object | None = None,
    update_step: int = 0,
    training_stage: str,
    gamma_per_decision: float,
    gae_lambda: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Save the complete actor, critic, optimizer, and behavior temperatures."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_id = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA_V4,
        "checkpoint_id": checkpoint_id,
        "contract": checkpoint_contract(model),
        "model_state_dict": model.state_dict(),
        **{
            f"{name}_state_dict": None if value is None else value.state_dict()
            for name, value in (("optimizer", optimizer), ("scheduler", scheduler), ("grad_scaler", grad_scaler))
        },
        "update_step": int(update_step),
        "training_stage": str(training_stage),
        "gamma_per_decision": float(gamma_per_decision),
        "gae_lambda": None if gae_lambda is None else float(gae_lambda),
        "ppo_gate_temperature": model.ppo_gate_temperature,
        "ppo_action_temperature": model.ppo_action_temperature,
        "ppo_continue_temperature": model.ppo_continue_temperature,
        "ppo_action_mix": model.ppo_action_mix,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
        "extra": dict(extra or {}),
    }
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return checkpoint_id


def load_actor_critic_checkpoint(
    path: str | Path,
    model: UniversalCardPolicyV4,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    grad_scaler: object | None = None,
    map_location: torch.device | str | None = None,
    restore_rng: bool = False,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a strict checkpoint after verifying V4 and catalog identities."""

    loaded = torch.load(Path(path), map_location=map_location, weights_only=False) if payload is None else payload
    if not isinstance(loaded, dict) or loaded.get("schema") != CHECKPOINT_SCHEMA_V4:
        raise ValueError("unsupported V4 actor-critic checkpoint")
    payload = loaded
    contract = payload.get("contract")
    expected_contract = checkpoint_contract(model)
    migrated_critic = False
    if contract != expected_contract:
        if not isinstance(contract, dict) or not isinstance(contract.get("model_config"), Mapping):
            raise ValueError("checkpoint model/catalog contract does not match")
        # 普通加载和升级价值头都要补齐新增字段的默认值，旧权重默认无延迟偏置。
        raw_cfg = contract["model_config"]
        old_cfg = {
            item.name: item.default
            for item in fields(type(model.config))
            if item.default is not MISSING
        }
        old_cfg.update(raw_cfg)
        if model.config.critic_privileged and not old_cfg.get("critic_privileged"):
            migrated_critic = True
            old_cfg["critic_privileged"] = True
            if "critic_priv_dim" not in raw_cfg:
                old_cfg["critic_priv_dim"] = model.config.critic_priv_dim
        if {**contract, "model_config": old_cfg} != expected_contract:
            raise ValueError("checkpoint model/catalog contract does not match")
    if migrated_critic:
        result = model.load_state_dict(payload["model_state_dict"], strict=False)
        critic_prefixes = ("priv_encoder", "win_head", "short_head")
        if result.unexpected_keys or any(
            not key.startswith(critic_prefixes) for key in result.missing_keys
        ):
            raise ValueError("critic migration checkpoint has unexpected/missing keys")
    else:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    model.set_ppo_gate_temperature(float(payload["ppo_gate_temperature"]))
    model.set_ppo_action_temperature(float(payload["ppo_action_temperature"]))
    model.set_ppo_continue_temperature(float(payload.get("ppo_continue_temperature", 1.0)))
    model.set_ppo_action_mix(float(payload.get("ppo_action_mix", 0.0)))

    for name, value in (("optimizer", optimizer), ("scheduler", scheduler), ("grad_scaler", grad_scaler)):
        state = payload.get(f"{name}_state_dict")
        if value is not None and state is not None:
            value.load_state_dict(state)
    if restore_rng:
        torch.set_rng_state(payload["torch_rng_state"])
        cuda_state = payload.get("cuda_rng_state_all")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)
    return payload
