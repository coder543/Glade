"""Capture original CAMP+ layer outputs for native network qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


OUTPUTS = [
    "/head/conv1/Conv_output_0",
    "/head/Relu_1_output_0",
    "/head/Reshape_output_0",
    "/xvector/tdnn/nonlinear/relu/Relu_output_0",
    "/xvector/block1/tdnnd1/nonlinear1/batchnorm/BatchNormalization_output_0",
    "/xvector/block1/tdnnd1/nonlinear2/relu/Relu_output_0",
    "/xvector/block1/tdnnd1/cam_layer/linear_local/Conv_output_0",
    "/xvector/block1/tdnnd1/cam_layer/ReduceMean_output_0",
    "/xvector/block1/tdnnd1/cam_layer/AveragePool_output_0",
    "/xvector/block1/tdnnd1/cam_layer/Add_output_0",
    "/xvector/block1/tdnnd1/cam_layer/Mul_1_output_0",
    "/xvector/block1/Concat_output_0",
    "/xvector/transit1/linear/Conv_output_0",
    "/xvector/transit2/linear/Conv_output_0",
    "/xvector/transit3/linear/Conv_output_0",
    "/xvector/stats/Concat_output_0",
    "output",
]


def prepare(source: Path, output: Path):
    import onnx

    model = onnx.load(source)
    existing = {value.name for value in model.graph.output}
    nodes = {name for node in model.graph.node for name in node.output}
    for name in OUTPUTS:
        if name not in nodes:
            raise ValueError(f"Missing source output {name}")
        if name not in existing:
            model.graph.output.append(
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    onnx.save(model, output)


def run(model: Path, features: Path, output: Path):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    # Retain unfused operator boundaries so each recorded result names exactly
    # the source operator that the native implementation is compared against.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"])
    values = np.fromfile(features, dtype="<f4").reshape(1, -1, 80)
    outputs = session.run(OUTPUTS, {"input": values})
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for index, (name, value) in enumerate(zip(OUTPUTS, outputs)):
        data = value.astype("<f4").tobytes()
        filename = f"{index:02d}.f32"
        (output / filename).write_bytes(data)
        records[name] = dict(
            file=filename, shape=list(value.shape), sha256=hashlib.sha256(data).hexdigest())
    manifest = dict(
        modelSHA256=hashlib.sha256(model.read_bytes()).hexdigest(),
        featuresSHA256=hashlib.sha256(features.read_bytes()).hexdigest(),
        onnxruntime=ort.__version__, graphOptimization="ORT_DISABLE_ALL", tensors=records)
    (output / "intermediates.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--model", type=Path, required=True)
    execute.add_argument("--features", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
    else:
        run(args.model, args.features, args.output)
