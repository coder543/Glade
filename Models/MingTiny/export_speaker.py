"""Convert Ming Tiny's CAMP+ graph to a dynamic native MLX network.

Only the checkpoint's known graph is accepted. Shape-only ONNX subgraphs are
replaced with their equivalent dynamic operations; learned tensors remain FP32.
Install onnx, numpy and safetensors in an authoring venv before running.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from safetensors.numpy import save_file


SOURCE_SHA256 = "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"


def attributes(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def convert(source: Path, destination: Path) -> dict:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("CAMP+ graph differs from the expected checkpoint graph")
    if destination.exists():
        raise FileExistsError(destination)
    graph = onnx.load(source).graph
    tensors = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            tensors[node.output[0]] = onnx.numpy_helper.to_array(attributes(node)["value"])
    nodes = list(graph.node)
    by_name = {node.name: node for node in nodes}
    output_weights = {}
    operations = []

    def tensor(name, transform=None):
        array = np.asarray(tensors[name])
        if array.dtype != np.float32:
            raise ValueError(f"Unexpected learned dtype for {name}: {array.dtype}")
        if transform:
            array = array.transpose(transform)
        value = np.ascontiguousarray(array)
        if name in output_weights and not np.array_equal(output_weights[name], value):
            raise ValueError(f"Conflicting tensor layout for {name}")
        output_weights[name] = value
        return name

    def emit(kind, node, inputs=None, **kwargs):
        operations.append(
            dict(kind=kind, name=node.name, inputs=list(inputs or node.input),
                 output=node.output[0], **kwargs)
        )

    def constant(name):
        return np.asarray(tensors[name]).tolist()

    # The preceding transpose and unsqueeze become a direct channels-last head
    # input [B, frequency, time, 1]. There is no data-dependent dimension change.
    if nodes[0].op_type != "Transpose" or attributes(nodes[0]) != {"perm": [0, 2, 1]}:
        raise ValueError("Unexpected CAMP+ input layout")
    if nodes[2].op_type != "Unsqueeze" or constant(nodes[2].input[1]) != [1]:
        raise ValueError("Unexpected CAMP+ input channel axis")
    emit("inputHead", nodes[2], ["input"])
    skip_outputs = {nodes[i].output[0] for i in range(3)}

    # The head flattens channel/frequency, preserving channel-major ordering.
    head_output = by_name["/head/Reshape"]
    emit_at = {head_output.name: ("flattenHead", [head_output.input[0]], {})}
    for node in nodes:
        if node.name.startswith("/head/") and nodes.index(node) >= 29 and nodes.index(node) <= 49:
            skip_outputs.add(node.output[0])

    # The official SpkembExtractor enables ONNX Runtime graph optimizations.
    # Its Pad/AveragePool fusion sets count_include_pad=1, including for this
    # graph's zero-width Pad. Preserve that observed runtime convention rather
    # than the different unoptimized ONNX default for the incomplete segment.
    summaries = 0
    for node in nodes:
        if node.op_type != "AveragePool":
            continue
        prefix = node.name.removesuffix("/AveragePool")
        attrs = attributes(node)
        if attrs != {"ceil_mode": 1, "kernel_shape": [100], "pads": [0, 0], "strides": [100]}:
            raise ValueError("Unexpected CAMP+ context pooling")
        pad = by_name[prefix + "/Pad"]
        if constant(pad.input[1]) != [0] * 6:
            raise ValueError("Unexpected nonzero CAMP+ context padding")
        context_input = pad.input[0]
        mean = by_name[prefix + "/ReduceMean"]
        if list(mean.input) != [context_input] or attributes(mean) != {"axes": [-1], "keepdims": 1}:
            raise ValueError("Unexpected global CAMP+ context mean")
        end = by_name[prefix + "/Add"]
        emit_at[end.name] = (
            "contextSummary", [context_input],
            {"segmentFrames": 100, "countIncludePadding": True},
        )
        first_index = nodes.index(mean)
        last_index = nodes.index(end)
        skip_outputs.update(n.output[0] for n in nodes[first_index:last_index + 1])
        summaries += 1
    if summaries != 52:
        raise ValueError(f"Expected 52 context blocks, found {summaries}")

    statistics = by_name["/xvector/stats/Concat"]
    stats_input = by_name["/xvector/stats/ReduceMean"].input[0]
    emit_at[statistics.name] = ("statistics", [stats_input], {})
    stats_start = nodes.index(by_name["/xvector/stats/ReduceMean"])
    stats_end = nodes.index(statistics)
    skip_outputs.update(n.output[0] for n in nodes[stats_start:stats_end + 1])

    for node in nodes:
        if node.name in emit_at:
            kind, inputs, extras = emit_at[node.name]
            emit(kind, node, inputs, **extras)
            continue
        if node.output[0] in skip_outputs or node.op_type == "Constant":
            continue
        attrs = attributes(node)
        if node.op_type == "Conv":
            rank = len(attrs["kernel_shape"])
            if attrs["group"] != 1 or rank not in (1, 2):
                raise ValueError("Unsupported CAMP+ convolution")
            pads = attrs["pads"]
            if pads[:rank] != pads[rank:]:
                raise ValueError("Asymmetric CAMP+ convolution padding")
            layout = (0, 2, 1) if rank == 1 else (0, 2, 3, 1)
            weight = tensor(node.input[1], layout)
            bias = tensor(node.input[2]) if len(node.input) == 3 else None
            emit("conv", node, [node.input[0]], weight=weight, bias=bias,
                 stride=attrs["strides"], padding=pads[:rank], dilation=attrs["dilations"])
        elif node.op_type == "BatchNormalization":
            if attrs["training_mode"] != 0:
                raise ValueError("Training batch normalization cannot be converted")
            emit("batchNorm", node, [node.input[0]], epsilon=attrs["epsilon"],
                 scale=tensor(node.input[1]), bias=tensor(node.input[2]),
                 mean=tensor(node.input[3]), variance=tensor(node.input[4]))
        elif node.op_type in ("Relu", "Sigmoid", "Add", "Mul"):
            emit({"Relu": "relu", "Sigmoid": "sigmoid", "Add": "add", "Mul": "multiply"}[node.op_type],
                 node)
        elif node.op_type == "Concat":
            if attrs != {"axis": 1}:
                raise ValueError("Unexpected CAMP+ concatenation axis")
            emit("concatenate", node)
        elif node.op_type == "Unsqueeze" and constant(node.input[1]) == [-1]:
            emit("addTimeAxis", node, [node.input[0]])
        elif node.op_type == "Squeeze" and constant(node.input[1]) == [2]:
            emit("removeTimeAxis", node, [node.input[0]])
        else:
            raise ValueError(f"Unconverted CAMP+ operator: {node.op_type} {node.name}")

    available = {"input"}
    for operation in operations:
        if not all(name in available for name in operation["inputs"]):
            raise ValueError(f"Dangling input in {operation}")
        if operation["output"] in available:
            raise ValueError("Duplicate output in CAMP+ graph")
        available.add(operation["output"])
    if operations[-1]["output"] != "output":
        raise ValueError("Missing CAMP+ output")
    manifest = dict(
        schemaVersion=1, modelFamily="ming_3_tts_tiny_speaker",
        sourceSHA256=digest, weights="speaker-weights.safetensors",
        input="input", output="output", featureBins=80, embeddingDimension=192,
        sourceRuntime=dict(
            name="onnxruntime", version="1.23.2", graphOptimization="ORT_ENABLE_ALL",
            contextPoolCountIncludePadding=True,
        ),
        weightShapes={name: list(value.shape) for name, value in output_weights.items()},
        operations=operations,
    )
    destination.mkdir(parents=True)
    save_file(output_weights, str(destination / manifest["weights"]))
    (destination / "speaker-network.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return dict(
        sourceSHA256=digest, sourceOperators=len(nodes), nativeOperators=len(operations),
        # Exported tensors include running statistics, fixed affine constants,
        # and folded Conv/BatchNorm values; this is not a learned-parameter count.
        contextBlocks=summaries, storedTensorElements=sum(t.size for t in output_weights.values()),
        weightBytes=sum(t.nbytes for t in output_weights.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(convert(arguments.source, arguments.output), indent=2))
