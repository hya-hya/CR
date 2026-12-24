"""从最近一轮已登记的学生权重导出等价的扩容副本。不建局、不更新训练目录。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fl_royale.models import digest, local_catalog
from fl_royale.on_device.python.replay_policy import Hog26Policy
from fl_royale.rewards import EXPANDED_PARAMETERS, EXTRA_SHAPES, PARAMETERS
from fl_royale.train_rewards import parent_checkpoint, read, run, write
from fl_royale.training import tracking_rules
from native_runner.training.replay252k.export import write_mobile_weights
from native_runner.training.replay252k.skills import EXPANSION, expand


def check_mobile(parent, mobile):
    """使用连续历史、不同手牌、技能门和四槽落点，逐元素核对原始策略与新导出。"""
    with np.load(parent, allow_pickle=False) as old, np.load(mobile, allow_pickle=False) as new:
        if set(new) != set(old) | set(EXTRA_SHAPES) or set(old).intersection(EXTRA_SHAPES):
            raise ValueError("导出前后参数集合不符")
        for key in old:
            np.testing.assert_array_equal(new[key], old[key], err_msg=key, strict=True)
        policies = [Hog26Policy(old), Hog26Policy(new)]
    if policies[0].expanded or not policies[1].expanded:
        raise ValueError("端上模型未正确识别扩容分支")
    for policy in policies:
        policy.enable_opponent_tracking(*tracking_rules())
        policy.opponent.update(0, (), 4)
    deck = [policies[0].cards[c] for c in policies[0].deck]
    rng = np.random.default_rng(712)
    for i in range(96):
        tick = 130 + 5 * i
        slots = np.roll(np.arange(8), i % 8)[:4]
        hand = np.asarray(deck)[slots]
        extra = np.zeros(112, np.int32)
        extra[:4] = np.asarray([1, 2, 1, 0, 0, 0, 0, 0])[slots]
        extra[4:7] = deck[:3]
        extra[15] = i % 2
        extra[16:] = rng.integers(0, 1200, 96)
        board = np.zeros(82, np.int32)
        board[0] = tick
        board[2:6] = hand
        board[6:18] = [7728, 4858, 4858] * 4
        board[7] -= i * 9
        board[18:] = rng.integers(0, 1200, 64)
        cards = hand[: i % 5].tolist()
        results = []
        for policy in policies:
            if i and i % 6 == 0:
                policy.append(deck[i % 8], 1 + (i // 6) % 2, 100 + i, tick)
            board[1] = tick - policy.tick
            policy.opponent.update(tick, (), 4)
            joint, scene, parts = policy.joint_scores(board, extra, cards, 80000)
            grids = [policy.joint_grid(parts, scene, c, j) for j, c in enumerate(hand)]
            if not np.isfinite(grids).all() or not np.isfinite(joint[[0, *cards]]).all():
                raise ValueError("端上输出异常")
            results.append(np.concatenate((joint, scene, np.ravel(grids))))
        np.testing.assert_array_equal(*results, strict=True, err_msg=f"第 {tick} 拍输出偏差")
    return {"decisions": 96, "grids": 384, "max_abs_error": 0}


def export(root, output):
    root = root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("请指定训练目录以外的新目录")
    info = run(root, check=True, expand_policy=True)
    rounds = read(root / "rounds.json")
    parent = parent_checkpoint(root, rounds, local_catalog().select())
    if not rounds or digest(parent) != info["parent"]:
        raise ValueError("缺少已核验的父权重或断点发生变化")
    old_mobile = parent.with_name("candidate-mobile.npz")
    audit = read(parent.parent.parent / "wall-clock.json")["audit"]
    if digest(old_mobile) != audit["mobile_sha"]:
        raise ValueError("父模型端上权重摘要不符")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    if "policy_expansion" in state:
        raise ValueError("该模型已完成扩容")
    expanded = expand(state, info["parent"])
    expanded.pop("terminal_reward_training", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "export"
        stage.mkdir()
        checkpoint, mobile = stage / "expanded.pt", stage / "replay.npz"
        torch.save(expanded, checkpoint)
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        write_mobile_weights(loaded, mobile, tactics=True)
        parity = check_mobile(old_mobile, mobile)
        with np.load(mobile, allow_pickle=False) as data:
            for key, tensor in loaded["rl_heads"].items():
                np.testing.assert_array_equal(data[key], tensor.numpy(), strict=True, err_msg=key)
            total = sum(data[k].size for k in data if k != "ids")
            old_trainable = sum(data[k].size for k in PARAMETERS)
            trainable = sum(data[k].size for k in EXPANDED_PARAMETERS)
        if digest(parent) != info["parent"] or digest(old_mobile) != audit["mobile_sha"]:
            raise ValueError("导出期间父权重发生变化")
        report = {
            "expansion": EXPANSION,
            "parent_round": rounds[-1]["round"],
            "parent_sha": info["parent"],
            "checkpoint_sha": digest(checkpoint),
            "mobile_sha": digest(mobile),
            "parity": parity,
            "parameters_before": total - (trainable - old_trainable),
            "parameters_after": total,
            "reward_parameters_before": old_trainable,
            "reward_parameters_after": trainable,
            "trained_rounds_after_expansion": 0,
        }
        write(stage / "manifest.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export(args.directory, args.output), ensure_ascii=False, indent=2))
