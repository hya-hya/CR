"""按手机构建清单查找真正出战的学生权重，并对照包内 FirstLight 的动作和循环状态。"""

import argparse
import hashlib
import json
import zipfile
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from fl_royale.models import digest, local_catalog
from fl_royale.research.mobile_inference.schema import inputs_for, representative_batch
from fl_royale.reward_match import TeacherDraws
from native_runner.training.v4 import frozen_teacher


def scored_rounds(rounds, student_sha):
    """停更时同一份权重可能多次出战。只认出战摘要，不能按文件夹名推测。"""
    return [
        {
            key: row[key]
            for key in ("round", "recipe", "wins", "draws", "losses", "games", "win_rate", "by_opponent")
            if key in row
        }
        for row in rounds
        if row.get("scored_sha") == student_sha
    ]


@torch.inference_mode()
def compare_teacher(onnx, teacher):
    """使用导出接口的固定测试输入，覆盖新局重置、连续推理和出手分支。"""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(onnx, sess_options=options, providers=["CPUExecutionProvider"])
    keys = [v.name for v in session.get_inputs()]
    model = frozen_teacher.prepare(teacher.load("cpu").model)
    state = model.initial_state(1)
    batch = representative_batch()
    values = [x.numpy() for _, x in inputs_for(batch, state)]
    compact = batch.trim_il_padding()
    draws = TeacherDraws([1783114696])
    max_error = 0.0
    actions = 0
    cases = 96
    for i in range(cases):
        start = i % 12 == 0
        values[-2] = np.array([start], np.uint8)
        values[-1] = draws.take([0])
        if i % 3 == 2:
            values[-1][0, 0] = 0.999999
        reference = session.run(None, dict(zip(keys, values, strict=True)))
        result = model.act_with_uniforms(
            compact, state, episode_start=torch.tensor([start]), uniforms=torch.from_numpy(values[-1])
        )
        actions += int(reference[1][0] > 0)
        for expected, field in zip(reference[:6], fields(result.actions), strict=True):
            np.testing.assert_array_equal(expected, getattr(result.actions, field.name).numpy(), err_msg=f"第 {i} 步")
        state = result.next_state
        for actual, expected in zip((state.hidden, state.cell), reference[6:], strict=True):
            np.testing.assert_allclose(actual.numpy(), expected, atol=1e-5, rtol=1e-5, equal_nan=False)
            max_error = max(max_error, float(np.max(abs(actual.numpy() - expected))))
        # 两个实现各自回传自己的记忆，避免用参考值重置训练模型而掩盖误差累积。
        values[-4:-2] = reference[6:]
    if not 0 < actions < cases:
        raise ValueError("缺少出手或等待的对照")
    return {"cases": cases, "action_cases": actions, "max_state_error": max_error}


def read_build(build_dir):
    manifest = json.loads((build_dir / "fl-royale.build.json").read_bytes())
    apk = build_dir / "fl-royale.apk"
    if digest(apk) != manifest["apk_sha256"]:
        raise ValueError("安装包与构建清单不符")
    teacher = local_catalog().select("firstlight_hog26_legacy")
    models = {m["id"]: m for m in manifest["models"]}
    student = models["hog26_tactics"]
    if models[teacher.id]["checkpoint_sha256"] != teacher.sha256:
        raise ValueError("手机包与本仓使用不同的老师权重")
    with zipfile.ZipFile(apk) as archive:

        def asset(name, filename):
            data = archive.read(f"assets/firstlight/models/{name}/{filename}")
            if hashlib.sha256(data).hexdigest() != models[name]["sha256"]:
                raise ValueError(f"包内模型与构建清单不符 {name}")
            return data

        mobile = asset("hog26_tactics", "replay.npz")
        onnx = asset(teacher.id, "policy.onnx")
    return manifest, teacher, student, mobile, onnx


def verify_build(build_dir, training_dir):
    _, teacher, student, _, onnx = read_build(build_dir)
    sha = student["replay_checkpoint_sha256"]
    rounds = json.loads((training_dir / "rounds.json").read_bytes())
    return {
        "student_sha": sha,
        "scored_rounds": scored_rounds(rounds, sha),
        "teacher_sha": teacher.sha256,
        "teacher_decoder": compare_teacher(onnx, teacher),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, help="包含手机 APK 和构建清单的目录")
    parser.add_argument("training_dir", type=Path, help="包含 rounds.json 的师生训练目录")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify_build(args.build_dir, args.training_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
