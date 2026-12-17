"""对手内存标签、公开轮转和两条训练路径的回归。"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from native_runner.crx_engine.re.hog_il_produce import HogLaneResult, write_hog_shard
from native_runner.tests.test_training_v4_lane_graph import _OPTIONS, _example, _grads, _reference
from native_runner.tests.test_training_v4_model import _batch, _catalog
from native_runner.tests.test_training_v4_rebuild import _sequence
from native_runner.training.v4 import lane_batches, lane_graph, training_core
from native_runner.training.v4.cache import ILCacheChunkRefV1, load_il_cache_shard
from native_runner.training.v4.forecast import HORIZONS
from native_runner.training.v4.imitation import collate_padded_il_sequences, slice_il_sequence
from native_runner.training.v4.model import UniversalCardPolicyV4
from native_runner.training.v4.opponent import memory_row, opponent_losses, opponent_targets
from native_runner.training.v4.tensors import TimeMajorRecords
from native_runner.training.v4.train_imitation_cache import _DistributedImitationModule

_BEFORE = [70000, 2, 3, 4, 5, 6, 7, 8, 9]
_AFTER = [40900, 2, 6, 4, 5, 7, 8, 9, 3]


def _targets(rows, *, public=None, gap=None, reset=None):
    t = len(rows)
    valid = torch.ones(t, 1, dtype=torch.bool)
    start = torch.zeros_like(valid)
    start[0] = True
    if gap is not None:
        valid[gap] = False
    if reset is not None:
        start[reset] = True
    seq = SimpleNamespace(
        natural_time=True,
        valid_mask=valid,
        episode_start=start,
        opponent_memory=torch.tensor(rows)[:, None] if public is None else None,
        observations=TimeMajorRecords(public, t, 1) if public is not None else None,
    )
    return opponent_targets(seq, torch.tensor(HORIZONS), torch.full((10,), 3.0))


def test_memory_requires_stable_tick_and_unique_partition():
    catalog = _catalog()
    deck = catalog.raw_card_ids
    cards = [{"deckSlot": i, "cardId": cid} for i, cid in enumerate(deck)]
    enemy = {
        "owner": 0,
        "elixirRaw": 70000,
        "deck": cards,
        "hand": [dict(cards[i], handIndex=i) for i in reversed(range(4))],
        "cycle": [dict(cards[i + 4], cycleIndex=i) for i in range(4)],
    }
    raw = {"players": [{"owner": 1, "elixirRaw": 0}, enemy], "tickStable": True, "tick": 100}
    assert memory_row(raw, 0, deck, catalog, 100) == _BEFORE
    assert memory_row(raw, 0, deck, catalog, 105) == [-1] * 9
    assert memory_row(dict(raw, tickStable=False), 0, deck, catalog, 100) == [-1] * 9
    assert memory_row(raw, 1, deck, catalog, 100) == [0] + [-1] * 8
    enemy["cycle"][0]["cardId"] = cards[1]["cardId"]
    assert memory_row(raw, 0, deck, catalog, 100) == [70000] + [-1] * 8
    enemy["cycle"][0]["deckSlot"] = 1
    assert memory_row(raw, 0, deck, catalog, 100) == [70000] + [-1] * 8


def test_exact_cycle_and_first_future_play_at_window_boundary():
    rows = [_BEFORE] * 5 + [_AFTER] * 5
    targets = _targets(rows)
    assert targets.distance[0].tolist() == [0, 0, 0, 0, 1, 2, 3, 4]
    assert targets.cards[5].tolist() == _AFTER[1:]
    assert targets.elixir[5].item() == pytest.approx(4.09)
    assert targets.future[0].tolist() == [0, 3, 3]
    assert targets.future[1].tolist() == [3, 3, 3]
    assert targets.future[5].tolist() == [0, -1, -1]
    assert targets.future[6:].eq(-1).all()
    for options in ({"gap": 3}, {"reset": 3}):
        assert _targets(rows, **options).future[:3].eq(-1).all()
    assert _targets([_BEFORE]).future.eq(-1).all()


@pytest.mark.parametrize(
    "bad",
    [
        [70000, *_AFTER[1:]],
        [40900, *_BEFORE[1:]],
        [40900, 2, 6, 4, 5, 8, 7, 9, 3],
        [40900, 6, 7, 4, 5, 8, 9, 2, 3],
        [40900, 2, 6, 4, 5, 7, 8, 9, 2],
        [40900, 2, 6, 4, 5, 7, 8, 9, 15],
        [-1] * 9,
    ],
)
def test_unverified_spend_or_conflicting_cycle_blocks_lookahead(bad):
    assert _targets([_BEFORE, bad, _AFTER]).future[0].eq(-1).all()


def test_public_labels_match_by_identity_and_skip_unknown():
    obs = _batch(3)
    obs.match_scalars[:, 15:17] = torch.tensor([[0.7, 0.7], [0.41, 0.41], [1.0, 1.0]])
    cards = obs.opponent_cards
    cards.mask.zero_()
    cards.card_vocab_id.zero_()
    for i, states in enumerate((((7, 3),), ((3, 4), (7, 2)), ((3, 4), (7, 2)))):
        for j, (cid, d) in enumerate(states):
            cards.card_vocab_id[i, j] = cid
            cards.mask[i, j] = True
            cards.runtime_features[i, j, 6:9] = torch.tensor([2 / 3, d / 4, 1])
    targets = _targets(range(3), public=obs)
    assert targets.future.tolist() == [[3] * 3, [-1] * 3, [-1] * 3]
    assert targets.distance[1].tolist() == [4, 2] + [-1] * 6
    assert targets.elixir[-1] == -1
    cards.runtime_features[1, 1, 7] = 0.75
    assert _targets(range(3), public=obs).future.eq(-1).all()


def test_empty_targets_have_zero_loss_and_gradient():
    logits = torch.randn(2, 81, requires_grad=True)
    losses = opponent_losses(logits, _targets([[-1] * 9] * 2))
    assert losses.tolist() == [0.0] * 4
    losses.sum().backward()
    assert logits.grad.eq(0).all()


def test_memory_survives_shard_roundtrip_and_padding(tmp_path):
    memory = torch.tensor([_BEFORE, _AFTER])[:, None]
    seq = replace(_sequence(), opponent_memory=memory)
    dest = tmp_path / "test.cril.zst"
    write_hog_shard(
        dest,
        [HogLaneResult("a", 1, sequence=seq, decision_frame_count=2)],
        shard_id="test",
        contract={"opponent_labels": "memory-v1"},
    )
    shard = load_il_cache_shard(dest.with_suffix(".json")).stage(torch.device("cpu"))
    torch.testing.assert_close(shard.sequence(0).opponent_memory, memory)
    padded = collate_padded_il_sequences([seq, slice_il_sequence(seq, 1, 2)])
    batch = shard.load_batch([ILCacheChunkRefV1(0, 0, 2), ILCacheChunkRefV1(0, 1, 1)], time_steps=2, flat=True)
    torch.testing.assert_close(batch.sequence.opponent_memory, padded.opponent_memory)
    assert padded.opponent_memory[1, 1].eq(-1).all()


def _training_example(monkeypatch, device="cpu"):
    original, _, seq = _example(monkeypatch, device)
    model = UniversalCardPolicyV4(
        original.catalog,
        ability_catalog=original.ability_catalog,
        entity_archetype_catalog=original.entity_archetype_catalog,
        effect_catalog=original.effect_catalog,
        mechanic_profile_catalog=original.mechanic_profile_catalog,
        config=replace(original.config, opponent_prediction=True),
    ).to(device)
    model.opponent_costs.fill_(3.0)
    seq.opponent_memory = torch.tensor([_BEFORE, _AFTER, _AFTER], device=device)[:, None].repeat(1, 3, 1)
    return model, seq


def test_private_labels_do_not_enter_policy_and_sparse_gradients_match(monkeypatch):
    model, seq = _training_example(monkeypatch)
    state = model.initial_state(seq.batch_size)
    module = _DistributedImitationModule(model, fast_il=True)

    def evaluate(sequence):
        return module(sequence, state, validate=True, preencode_observations=True)

    ev = evaluate(seq)
    other = evaluate(replace(seq, opponent_memory=seq.opponent_memory.flip(0)))
    for attr in ("opponent_logits", "value", "log_prob"):
        torch.testing.assert_close(getattr(ev, attr), getattr(other, attr))
    targets = opponent_targets(seq, model.horizons, model.opponent_costs)
    terms = opponent_losses(ev.opponent_logits, targets)
    _, base, _, _ = _reference(model, seq, state)
    expected = base + 0.3 * terms.mean()
    expected.backward()
    grads = _grads(model)
    assert grads["opponent_head.base.weight"].norm() > 0
    assert grads["opponent_head.card.weight"].norm() > 0
    model.zero_grad(set_to_none=True)
    packed = lane_batches.prepare_batch(model, seq)
    x = packed.inputs()
    features = lane_graph.encode(model.lane_encoder, x)
    inputs = model._core_input(features)[:9].view(3, 3, -1)
    hidden, _, _ = training_core.training_ops.recurrent_sequence(
        inputs, state.hidden, state.cell, seq.episode_start[0], model.lstm_core.sequence_weights(), True
    )
    actual, _, aux = lane_graph.objective(
        model,
        x,
        features,
        lane_batches._pad(hidden.flatten(0, 1), packed.capacity.frames),
        SimpleNamespace(**vars(_OPTIONS), opponent_weight=0.3),
    )
    actual.backward()
    torch.testing.assert_close(aux[1:], terms)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(_grads(model), grads, atol=1e-5, rtol=2e-4)


@pytest.mark.parametrize("distances", [[0, 0, 0, 0, 0], [0, 1, 2, 2, 4]])
def test_impossible_public_state_is_not_supervised(distances):
    obs = _batch(2)
    obs.match_scalars[:, 15:17] = 0.4
    cards = obs.opponent_cards
    cards.mask[:, :5] = True
    cards.card_vocab_id[:, :5] = torch.arange(2, 7)
    for j, d in enumerate(distances):
        cards.runtime_features[:, j, 6:9] = torch.tensor([(2 if d else 1) / 3, d / 4, 1])
    targets = _targets(range(2), public=obs)
    assert targets.elixir.eq(-1).all()
    assert targets.distance.eq(-1).all()
    assert targets.future.eq(-1).all()


def test_timing_and_card_metrics_have_separate_denominators():
    from native_runner.training.v4.opponent import opponent_metrics, opponent_sums

    targets = _targets([_BEFORE, _AFTER])
    logits = torch.zeros(2, 81)
    play = logits[:, 51:].view(2, 3, 10)
    # 三个窗口中两次判断出牌，一次猜中时机和牌名，另一次只猜中牌名。
    play[0, :2, 1] = 3
    play[0, 1:, 3] = 2
    sums = opponent_sums(logits, targets)
    metrics = opponent_metrics(torch.stack((torch.zeros_like(sums), sums)))
    assert metrics["opponent_memory_play_timing_accuracy"] == 2 / 3
    assert metrics["opponent_memory_play_card_accuracy"] == 2 / 3
    assert metrics["opponent_memory_play_joint_recall"] == 1 / 3
    assert metrics["opponent_memory_play_card_accuracy_count"] == 3
    assert "opponent_public_play_card_accuracy" not in metrics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 图")
def test_graph_reuse_clears_unknown_targets_and_gradients(monkeypatch):
    model, seq = _training_example(monkeypatch, "cuda")
    state = model.initial_state(seq.batch_size)
    opts = SimpleNamespace(**vars(_OPTIONS), opponent_weight=0.3)
    batch = lane_batches.prepare_batch(model, seq)
    step = lane_graph.StepGraph(model, batch, opts)
    for missing in (False, True):
        if missing:
            seq.opponent_memory.fill_(-1)
            batch = lane_batches.prepare_batch(model, seq)
        model.zero_grad(set_to_none=True)
        _, loss, _, aux = lane_graph._eager_step(model, batch, state, opts)
        grads = _grads(model)
        model.zero_grad(set_to_none=True)
        _, actual, _, actual_aux = step.run(batch, state)
        torch.testing.assert_close(actual, loss, atol=2e-4, rtol=1e-3)
        torch.testing.assert_close(actual_aux, aux, atol=2e-4, rtol=1e-3)
        if missing:
            assert actual_aux[1:].eq(0).all()
        for name, expected in grads.items():
            error = (model.get_parameter(name).grad - expected).norm()
            assert error <= 0.01 * expected.norm() + 1e-6, name


def test_pre_opponent_checkpoint_loads_without_new_parameters(tmp_path, monkeypatch):
    from native_runner.training.v4.checkpoint import load_actor_critic_checkpoint, save_actor_critic_checkpoint

    path = tmp_path / "before.pt"
    model, _, _ = _example(monkeypatch)
    save_actor_critic_checkpoint(path, model, training_stage="imitation", gamma_per_decision=0.99)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    del payload["contract"]["model_config"]["opponent_prediction"]
    load_actor_critic_checkpoint(path, model, payload=payload)
    with pytest.raises(ValueError, match="contract"):
        load_actor_critic_checkpoint(path, _training_example(monkeypatch)[0], payload=payload)
