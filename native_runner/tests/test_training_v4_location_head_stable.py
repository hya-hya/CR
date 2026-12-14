"""验证位置头数值稳定机制的有界性、梯度有限性与检查点双向兼容加载。"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from native_runner.training.v4.checkpoint import save_actor_critic_checkpoint
from native_runner.training.v4.config import ModelConfigV4
from native_runner.training.v4.factory import build_production_model_v4
from native_runner.training.v4.policy_session import load_policy_v4


def test_stable_location_head_bounds_extreme_weights_and_preserves_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_production_model_v4(device=device, config=ModelConfigV4(location_head_stable=True))
    # 极端放大位置头各层权重 100 倍，模拟无约束训练中的权重漂移。
    with torch.no_grad():
        for module in (model.location_condition, model.location_film, model.location_key, model.location_query):
            for param in module.parameters():
                param.mul_(100.0)
        model.location_log_scale.fill_(10.0)

    batch = 3
    decoder_context = torch.randn(batch, model.config.decoder_hidden_dim, device=device, requires_grad=True)
    candidate_memory = torch.randn(batch, model.config.candidate_dim, device=device, requires_grad=True)
    spatial_memory = torch.randn(
        batch,
        model.config.spatial_hidden_channels,
        model.config.board_height,
        model.config.board_width,
        device=device,
        requires_grad=True,
    )

    autocast_enabled = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
        logits, keys = model._location_logits(decoder_context, candidate_memory, spatial_memory)

    assert logits.dtype == torch.float32
    assert keys.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.isfinite(keys).all()
    # QK-Norm 后 |<q, k>| / sqrt(d) <= sqrt(d)，scale 钳制上限为 3.0。
    upper_bound = 3.0 * math.sqrt(keys.shape[1]) + 1e-2
    assert float(logits.abs().max()) <= upper_bound
    assert float(keys.mean(dim=1).abs().max()) < 1e-4
    assert float((keys.var(dim=1, unbiased=False) - 1.0).abs().max()) < 1e-2

    # 切回有效区间验证 location_log_scale 梯度正常回传。
    with torch.no_grad():
        model.location_log_scale.fill_(0.0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
        logits2, keys2 = model._location_logits(decoder_context, candidate_memory, spatial_memory)
    loss = logits2.square().mean() + keys2.square().mean()
    loss.backward()
    assert model.location_log_scale.grad is not None and torch.isfinite(model.location_log_scale.grad).all()
    assert decoder_context.grad is not None and torch.isfinite(decoder_context.grad).all()


def test_load_policy_v4_auto_restores_stable_and_legacy_checkpoints(tmp_path: Path) -> None:
    # 1. 新稳定版检查点自动以 location_head_stable=True 恢复。
    stable = build_production_model_v4(device="cpu", config=ModelConfigV4(location_head_stable=True)).eval()
    with torch.no_grad():
        stable.location_log_scale.fill_(0.5)
    stable_path = tmp_path / "stable.pt"
    save_actor_critic_checkpoint(
        stable_path, stable, update_step=7, training_stage="imitation", gamma_per_decision=0.99,
    )
    loaded_stable = load_policy_v4(stable_path, device="cpu")
    assert loaded_stable.model.config.location_head_stable is True
    assert torch.allclose(loaded_stable.model.location_log_scale, torch.tensor(0.5))

    # 2. 模拟历史检查点（contract 中无 location_head_stable 字段），自动以 False 严格加载。
    legacy = build_production_model_v4(device="cpu", config=ModelConfigV4(location_head_stable=False)).eval()
    legacy_path = tmp_path / "legacy.pt"
    save_actor_critic_checkpoint(
        legacy_path, legacy, update_step=3, training_stage="imitation", gamma_per_decision=0.99,
    )
    payload = torch.load(legacy_path, map_location="cpu", weights_only=False)
    payload["contract"]["model_config"].pop("location_head_stable")
    torch.save(payload, legacy_path)
    loaded_legacy = load_policy_v4(legacy_path, device="cpu")
    assert loaded_legacy.model.config.location_head_stable is False
    assert not hasattr(loaded_legacy.model, "location_log_scale")
