"""原生自对弈的策略同步和整轮更新约束。"""
from types import SimpleNamespace
import queue
import threading
import time

import pytest
import torch

from native_runner.crx_engine.re import ppo_selfplay as ppo
from native_runner.tests.test_training_v4_model import _batch, _model


def test_two_generations_use_current_decoder_and_sampling(tmp_path):
    model, local = _model().eval(), _model().eval()
    jobs, replies, stop = queue.Queue(), queue.Queue(), threading.Event()
    actor = ppo._RemotePolicy(jobs, replies, "test", 0, local)
    server = threading.Thread(target=ppo._serve_loop, args=(model, jobs, [replies], "cpu", stop))
    server.start()
    try:
        with torch.no_grad():
            for generation in ("a", "b"):
                model.gate_head[-1].bias[1].add_(1)
                ppo._configure_sampling(model, {"action_temperature": 0.1, "action_mix": 0.1})
                ppo._publish_actor_snapshot(model, tmp_path, generation)
                with pytest.raises(RuntimeError, match="版本"):
                    ppo._load_actor_snapshot(local, tmp_path, "stale")
                ppo._load_actor_snapshot(local, tmp_path, generation)
                assert ppo._sampling(local) == ppo._sampling(model)
                torch.testing.assert_close(local.state_dict(), model.state_dict())
                batch = _batch()
                inputs = [(ppo._slice_output(batch, i, 2), model.initial_state(1),
                           torch.ones(1, dtype=torch.bool)) for i in range(2)]
                for ctx, mb in actor.forward_batch(inputs):
                    out = actor.decode_local(mb, ctx)
                    scored = model._decode(mb, ctx, sample=False, forced_actions=out.actions,
                                           validate=True, **ppo._sampling(model))
                    torch.testing.assert_close(out.log_prob, scored.log_prob)
    finally:
        stop.set()
        server.join(timeout=5)
    assert not server.is_alive()


def test_oom_restores_partial_step_and_rng(monkeypatch):
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters())
    param = next(model.parameters())
    initial = param.detach().clone()
    args = SimpleNamespace(matches_per_update=1, lane_microbatch_size=None,
                           lane_minibatch_size=2, sequence_chunk_steps=64, ppo_epochs=2)
    rollout = SimpleNamespace(batch_size=2, time_steps=1, valid_mask=torch.ones(1, 2))
    monkeypatch.setattr(ppo, "_assemble_rollout", lambda *a: rollout)
    attempts = []

    def fail(*a, lane_microbatch_size, **kwargs):
        torch.testing.assert_close(param, initial)
        assert not optimizer.state
        attempts.append((lane_microbatch_size, torch.rand(1).item()))
        param.grad = torch.ones_like(param)
        optimizer.step()
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(ppo, "distributed_ppo_update_v4", fail)
    with pytest.raises(RuntimeError, match="回滚"):
        ppo._update_and_save(args, model, optimizer, None, torch.device("cpu"),
                             SimpleNamespace(checkpoint_sha256="a"), [None], 1, time.time(), 0, lambda x: None)
    torch.testing.assert_close(param, initial)
    assert attempts == [(2, attempts[0][1]), (1, attempts[0][1])]
    assert not optimizer.state and not model.training


def _fixture_worker(directory, jobs, results):
    """仅用于进程间传输和更新测试，使用固定的单步张量。"""
    torch.set_num_threads(1)
    local = _model()
    while True:
        task = jobs.get()
        if task is None:
            return
        generation, job, seed = task
        if job == 0:
            results.put((generation, job, "测试补采"))
            continue
        ppo._load_actor_snapshot(local, directory, generation)
        torch.manual_seed(seed)
        batch = _batch()
        with torch.no_grad():
            out = local.sample_for_ppo_rollout(batch, local.initial_state(2))
        lanes = [[ppo._LaneRow(
            ppo._slice_output(batch, i, 2), ppo._slice_output(out.actions, i, 2),
            float(out.log_prob[i]), float(out.value[i]), None,
            reward=float(1 - 2*i), terminated=True,
        )] for i in range(2)]
        term = SimpleNamespace(ended=True, winner=0, result_by_owner=(1., -1.))
        torch.save(dict(lanes=lanes, boots=[(0., None)]*2, terminals=[term, term]),
                   directory / f"{generation}-{job}.pt")
        results.put((generation, job, None))


def test_spawn_replaces_failed_match_and_saves_current_policy(tmp_path):
    ctx = ppo.tmp.get_context("spawn")
    settings = {"jobs": ctx.Queue(), "results": ctx.Queue()}
    proc = ctx.Process(target=_fixture_worker, args=(tmp_path, settings["jobs"], settings["results"]))
    workers = dict(pool_dir=tmp_path, done_dir=tmp_path, settings=settings, procs=[proc])
    model = _model().eval()
    ppo._configure_sampling(model, {"action_temperature": 0.15, "action_mix": 0.1})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    args = SimpleNamespace(matches_per_update=1, lane_microbatch_size=None,
                           lane_minibatch_size=2, sequence_chunk_steps=1, ppo_epochs=1,
                           round_timeout=60, seed=71, gamma=0.9997, gae_lambda=0.95,
                           checkpoint="test", out=tmp_path, runtime_sha256="a"*64)
    events = []
    proc.start()
    try:
        for step in range(2):
            assert ppo._run_update_proc(
                args, model, optimizer, ppo.PPOConfigV4(), torch.device("cpu"),
                SimpleNamespace(checkpoint_sha256="a"), workers, step, events.append,
            ) == step + 1
            saved = torch.load(tmp_path / f"ppo-step-{step+1:08d}.pt", weights_only=False)
            assert saved["ppo_action_temperature"] == 0.15 and saved["ppo_action_mix"] == 0.1
            torch.testing.assert_close(saved["model_state_dict"], model.state_dict())
    finally:
        settings["jobs"].put(None)
        proc.join(timeout=10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    assert proc.exitcode == 0
    assert len({e["generation"] for e in events if e["event"] == "match_done"}) == 2
    assert sum(e["event"] == "match_error" for e in events) == 2
