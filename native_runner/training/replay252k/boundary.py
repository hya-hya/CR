"""单轮训练的离线阶段断点。完整轮次仍须完成两组原生博弈和验证。"""

import hashlib
import json

import torch

from . import volume
from .training_core import HEADERS, SOURCE


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_pending(out, key, pending, counts):
    """把回放阶段的逐局覆盖、监督统计与原生博弈的起点绑定。"""
    if pending["train_history_mix"] != counts:
        raise ValueError("断点与训练统计不一致")
    if "lr_schedule" in key or "post_train" in key:
        from . import quality
        from .train import MOBILE_SCENARIOS

        quality.verify(out, pending, key, MOBILE_SCENARIOS)
    if key["version"] >= 5:
        if (pending.get("complete") is not False or pending.get("epoch") != 1
                or pending["train_recipe"].get("replay") != key.get("replay_recipe")
                or key.get("replay_recipe") != volume.REPLAY_RECIPE
                or pending.get("task_coverage") != key.get("task_coverage")
                or pending.get("task_unique_games") != key.get("task_unique_games")
                or counts["tasks"] != dict.fromkeys(volume.TASKS, key["target"])
                or pending["train_mask"]["games"] != key["target"]):
            raise ValueError("回放断点的配方、逐局覆盖或有效监督局次不符")
        volume.verify_coverage(out, pending, key["target"], specialist=key["options"]["hog26_only"] == "True")


def identity(args, out, parent_sha, players, cards, target):
    options = {key: str(value) for key, value in vars(args).items()
               if key not in {"out", "resume_games", "pause_before_arena", "resume_before_arena"}}
    sources = [*SOURCE.parent.glob("*.py"), SOURCE, *HEADERS, SOURCE.parent.parent / "cpp_loader.py"]
    sources.extend(SOURCE.parent.glob("batch_*.inc"))
    sources.append(SOURCE.parent / "batch_host.cpp")
    sources.append(SOURCE.parents[3] / "fl_royale/baseline/native_runner/probe/ppo_packets_v16.h")
    return dict(version=5, arena_games=volume.ARENA_GAMES, stage="pending_arena", options=options, parent_sha256=parent_sha,
                target=target, cards=cards, players={k: v.info["sha256"] for k, v in players.items()},
                sources={path.name: fingerprint(path) for path in sources},
                partitions={name: fingerprint(out / (name + ".txt"))
                            for name in ("train", "dev", "test", "hog26_train")})


def save(out, key, model, opponent, heads, stats, counts, *, offline_critic=None):
    pending = out / "pending-arena.pt"
    if pending.exists():
        raise FileExistsError(pending)
    tmp = pending.with_suffix(".tmp")
    if ("replay_recipe" in key) != (offline_critic is not None):
        raise ValueError("回放价值头与断点配方不符")
    critic = {"offline_critic": offline_critic.state_dict()} if offline_critic is not None else {}
    torch.save(dict(identity=key, policy=model.state_dict(), opponent=opponent.state_dict(), **critic,
                    heads=heads.state_dict(), stats=stats, counts=counts,
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(pending)
    info = dict(identity=key, sha256=fingerprint(pending), counts=counts,
                ppo_completed=0, duels_completed=0, complete=False)
    (out / "pending-arena.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))


def load(source, key, model, opponent, heads, *, offline_critic=None):
    pending = source / "pending-arena.pt"
    info = json.loads((source / "pending-arena.json").read_text())
    if info["identity"] != key or info["sha256"] != fingerprint(pending) or info["complete"] is not False:
        raise ValueError("离线断点、训练参数或输入摘要不符")
    state = torch.load(pending, map_location="cpu", weights_only=True)
    if state["identity"] != key or state["counts"] != info["counts"]:
        raise ValueError("离线断点与记录不一致")
    modules = [(model, "policy"), (opponent, "opponent"), (heads, "heads")]
    if ("offline_critic" in state) != (offline_critic is not None) or ("replay_recipe" in key) != ("offline_critic" in state):
        raise ValueError("回放价值头与断点配方不符")
    if offline_critic is not None:
        report = json.loads((source / "pending-dev.json").read_text())
        validate_pending(source, key, report, state["counts"])
        if "post_train" in key:
            from .quality import anchor_report

            if anchor_report(state["stats"]["anchor"]) != report["post_training"]["anchor"]:
                raise ValueError("后训练断点约束统计不一致")
        modules.append((offline_critic, "offline_critic"))
    for module, name in modules:
        module.load_state_dict(state[name])
        if not all(torch.isfinite(p).all() for p in module.parameters()):
            raise ValueError("离线断点参数异常")
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["stats"], state["counts"]


def plan_counts(plan, post, modes, n, unique, post_stats, task_games, extra):
    from .volume import TASKS

    mobile = [ids for (ids, _), mode in zip(plan, modes, strict=True) if mode]
    mobile.extend(ids for ids, _ in extra + post)
    return dict(general_games=sum(len(ids) for ids, _ in plan), games=sum(len(ids) for ids, _ in post),
                auxiliary_games=sum(len(ids) for ids, _ in extra),
                events=sum(int(n[ids].sum()) for ids, _ in plan + extra + post),
                mobile_games=sum(map(len, mobile)), mobile_events=sum(int(n[ids].sum()) for ids in mobile),
                unique=unique, steps=len(post), general_steps=len(plan), plays=int(post_stats[1].item()),
                tasks=dict(zip(TASKS, task_games.tolist(), strict=True)))
