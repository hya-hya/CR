"""本仓自训权重导出。逐个校验 ONNX 数值、动作与状态，不改动全局解码器。"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from fl_royale.models import LocalModel, digest
from .probe_export import FlatPolicy
from .schema import abi, inputs_for, representative_batch


def patch_bool_where(model: onnx.ModelProto) -> int:
    inferred = onnx.shape_inference.infer_shapes(model)
    value_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
        if value.type.HasField("tensor_type")
    }
    rewritten = []
    count = 0
    for node in inferred.graph.node:
        if node.op_type != "Where" or value_types.get(node.output[0]) != onnx.TensorProto.BOOL:
            rewritten.append(node)
            continue
        count += 1
        condition, a, b = node.input
        prefix = node.name or f"bool_where_{count}"
        inverted = prefix + "_inverse"
        selected_a = prefix + "_selected_a"
        selected_b = prefix + "_selected_b"
        rewritten.extend((
            onnx.helper.make_node("Not", [condition], [inverted], name=prefix + "_not"),
            onnx.helper.make_node("And", [condition, a], [selected_a], name=prefix + "_and_a"),
            onnx.helper.make_node("And", [inverted, b], [selected_b], name=prefix + "_and_b"),
            onnx.helper.make_node("Or", [selected_a, selected_b], list(node.output), name=prefix + "_or"),
        ))
    inferred.graph.ClearField("node")
    inferred.graph.node.extend(rewritten)
    model.CopyFrom(inferred)
    return count


def parity_steps():
    """桌面和设备共用六步采样顺序，覆盖状态回传和新局重置。"""
    rng = torch.Generator().manual_seed(71)
    for index in range(6):
        start = int(index in (0, 5))
        draws = torch.rand(1, 8, generator=rng)
        if start:
            draws.fill_(-1.0)
        if index in (2, 3):
            draws[0, 0] = draws[0, 4] = 0.999999
        yield torch.tensor([start], dtype=torch.uint8), draws


def write_device_reference(spec: LocalModel, destination: Path) -> None:
    """只向独立自检包写入张量和 PyTorch 参考值，不用作对局记录。"""
    model = spec.load().model
    batch = representative_batch()
    wrapper = FlatPolicy(model, batch).eval()
    args = tuple(value for _, value in inputs_for(batch, model.initial_state(1)))
    steps = list(parity_steps())
    with torch.no_grad(), destination.open("xb") as out:
        def write_input(tensor):
            value = tensor.detach().cpu().numpy()
            data = value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes()
            out.write(struct.pack(">I", len(data)))
            out.write(data)

        out.write(struct.pack(">4sII", b"FLP1", len(args), len(steps)))
        for arg in args[:-2]:
            write_input(arg)
        for start, draws in steps:
            write_input(start)
            write_input(draws)
            result = wrapper(*args[:-2], start, draws)
            if len(result) != 8:
                raise ValueError("PyTorch 输出数量不符")
            for i, tensor in enumerate(result):
                array = tensor.detach().cpu().numpy()
                if not np.isfinite(array).all():
                    raise ValueError("PyTorch 参考输出含非有限值")
                out.write(struct.pack(">I", array.size))
                out.write(array.astype(">i8" if i < 6 else ">f4").tobytes())
            args = (*args[:-4], *result[6:], start, draws)


def check_ort(final, wrapper, args, binding):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(final), options, providers=["CPUExecutionProvider"])
    for key, nodes in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
        for node, expected in zip(nodes, binding[key], strict=True):
            dtype = {"float32": "float", "int64": "int64", "uint8": "uint8"}[expected["dtype"]]
            if (node.name, node.shape, node.type) != (expected["onnx_name"], expected["shape"], f"tensor({dtype})"):
                raise ValueError(f"ONNX 接口不匹配 {node.name} {node.shape} {node.type} {expected}")
    cases = []
    ort_state = None
    for start, draws in parity_steps():
        args = (*args[:-2], start, draws)
        expected = wrapper(*args)
        values = [arg.detach().cpu().numpy() for arg in args]
        if ort_state is not None:
            values[-4:-2] = ort_state
        actual = session.run(None, {node.name: value for node, value in zip(session.get_inputs(), values, strict=True)})
        for output, got in zip(expected[:6], actual[:6], strict=True):
            np.testing.assert_array_equal(output.detach().cpu().numpy(), got)
        diff = []
        for output, got in zip(expected[6:], actual[6:], strict=True):
            reference = output.detach().cpu().numpy()
            if not np.isfinite(got).all():
                raise ValueError("ONNX 输出含非有限状态")
            np.testing.assert_allclose(reference, got, rtol=1e-5, atol=1e-5)
            diff.append(float(np.max(np.abs(reference - got))))
        cases.append({"start": int(start.item()), "actions": int(actual[1][0]), "state_max_abs_diff": diff})
        args = (*args[:-4], *expected[6:], *args[-2:])
        ort_state = actual[6:]
    return cases


def export(model_spec: LocalModel, destination: Path) -> dict:
    started = time.monotonic()
    loaded = model_spec.load()
    model = loaded.model
    for module in model.modules():
        module._non_persistent_buffers_set.clear()
    batch = representative_batch()
    state = model.initial_state(1)
    inputs = inputs_for(batch, state)
    args = tuple(value for _, value in inputs)
    wrapper = FlatPolicy(model, batch).eval()
    with torch.no_grad(), tempfile.TemporaryDirectory(dir=destination) as temp:
        eager = wrapper(*args)
        schema, binding = abi(inputs, eager)
        exported = torch.export.export(wrapper, args, strict=False)
        for expected, actual in zip(eager, exported.module()(*args), strict=True):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        raw = Path(temp) / "external.onnx"
        torch.onnx.export(exported, args=args, f=str(raw), dynamo=True, opset_version=18, external_data=True,
                          input_names=[item["onnx_name"] for item in binding["inputs"]],
                          output_names=[item["onnx_name"] for item in binding["outputs"]],
                          optimize=False, verify=False)
        onnx.checker.check_model(str(raw))
        graph = onnx.load(str(raw), load_external_data=True)
        rewrites = patch_bool_where(graph)
        final = Path(temp) / "policy.onnx"
        onnx.save_model(graph, str(final), save_as_external_data=False)
        onnx.checker.check_model(str(final))
        cases = check_ort(final, wrapper, args, binding)
        for name, obj in (("schema.json", schema), ("binding.json", binding)):
            (destination / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        final.replace(destination / final.name)
    final = destination / "policy.onnx"
    return {
        "id": model_spec.id, "checkpoint_sha256": loaded.checkpoint_sha256, "checkpoint_id": loaded.checkpoint_id,
        "training_stage": loaded.training_stage, "update_step": loaded.update_step,
        "sha256": digest(final), "bytes": final.stat().st_size, "state_width": state.hidden.shape[1],
        "torch": torch.__version__, "onnxruntime": ort.__version__, "graph_nodes": len(list(exported.graph.nodes)),
        "bool_where_rewrites": rewrites, "parity": cases, "seconds": round(time.monotonic() - started, 3),
    }
