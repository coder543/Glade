"""Pack Tiny's language backbone for native MLX, one expert projection at a time."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import struct
import subprocess

ALIGNMENT = 16_384
EXPERT = re.compile(r"^(model\.model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import mlx.core as mx
    import numpy as np

    if args.output.exists():
        raise ValueError("Use a new output directory; existing conversions remain immutable")
    args.output.mkdir(parents=True)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    rows, streams = {}, {}
    for filename in sorted(set(index["weight_map"].values())):
        stream = (args.checkpoint / filename).open("rb")
        streams[filename] = stream
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < header_size <= 64 * 1024 * 1024:
            raise ValueError(f"Invalid header {filename}")
        for name, row in json.loads(stream.read(header_size)).items():
            if name != "__metadata__":
                assert index["weight_map"][name] == filename and name not in rows
                start, end = row["data_offsets"]
                width = {"BF16": 2, "F32": 4}[row["dtype"]]
                assert end - start == math.prod(row["shape"]) * width
                assert 0 <= start <= end and 8 + header_size + end <= (args.checkpoint / filename).stat().st_size
                rows[name] = dict(row, file=filename, offset=8 + header_size + start, bytes=end - start)
    assert set(rows) == set(index["weight_map"])

    def read(name):
        row = rows[name]
        stream = streams[row["file"]]
        stream.seek(row["offset"])
        data = stream.read(row["bytes"])
        if len(data) != row["bytes"]:
            raise ValueError(f"Truncated source tensor {name}")
        return data

    def float_array(name):
        data = read(name)
        row = rows[name]
        if row["dtype"] == "BF16":
            value = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4")
        else:
            value = np.frombuffer(data, dtype="<f4")
        return value.reshape(row["shape"])

    output = (args.output / "weights.bin").open("xb")
    digest = hashlib.sha256()
    manifest = dict(schemaVersion=1, modelFamily="ming_3_tts_tiny_language",
                    alignment=ALIGNMENT, file="weights.bin", quantizedLinears={}, tensors={})

    def write(name, data, shape, dtype):
        assert name not in manifest["tensors"]
        padding = (-output.tell()) % ALIGNMENT
        output.write(b"\0" * padding)
        digest.update(b"\0" * padding)
        offset = output.tell()
        output.write(data)
        digest.update(data)
        manifest["tensors"][name] = dict(offset=offset, bytes=len(data), shape=shape, dtype=dtype)

    groups = {}
    for name in rows:
        match = EXPERT.fullmatch(name)
        if match:
            parent, expert, projection = match.groups()
            groups.setdefault(f"{parent}.{projection}", {})[int(expert)] = name
    assert len(groups) == 23 * 3
    mx.set_cache_limit(64 * 1024**2)
    # This is a bounded authoring process, not a user-facing runtime memory API.
    mx.set_memory_limit(1024**3)
    quality = {}
    for group, experts in sorted(groups.items()):
        assert set(experts) == set(range(128))
        shape = rows[experts[0]]["shape"]
        assert len(shape) == 2 and shape[1] % 64 == 0
        packed = np.empty((128, shape[0], shape[1] // 8), dtype="<u4")
        scales = np.empty((128, shape[0], shape[1] // 64), dtype="<f4")
        biases = np.empty_like(scales)
        error_square, source_square = 0.0, 0.0
        for expert in range(128):
            name = experts[expert]
            assert rows[name]["shape"] == shape
            source = float_array(name)
            array = mx.array(source, dtype=mx.float32)
            quantized, scale, bias = mx.quantize(array, group_size=64, bits=4, mode="affine")
            recovered = mx.dequantize(quantized, scale, bias, group_size=64, bits=4, mode="affine")
            error = mx.sum(mx.square(recovered - array))
            energy = mx.sum(mx.square(array))
            mx.eval(quantized, scale, bias, error, energy)
            packed[expert] = np.asarray(quantized)
            scales[expert] = np.asarray(scale)
            biases[expert] = np.asarray(bias)
            error_square += float(error.item())
            source_square += float(energy.item())
            del array, quantized, scale, bias, recovered, error, energy, source
        write(group + ".weight", packed.tobytes(), list(packed.shape), "uint32")
        write(group + ".scales", scales.tobytes(), list(scales.shape), "float32")
        write(group + ".biases", biases.tobytes(), list(biases.shape), "float32")
        manifest["quantizedLinears"][group] = dict(bits=4, groupSize=64)
        quality[group] = dict(weight_relative_rms=math.sqrt(error_square / source_square))
        print(group, quality[group], flush=True)
        del packed, scales, biases
        mx.clear_cache()
        gc.collect()

    for name, row in sorted(rows.items()):
        if not name.startswith("model.model.") or EXPERT.fullmatch(name):
            continue
        # Preserve source BF16 values elsewhere. Stable runtime router weights
        # are original BF16 values promoted exactly to Float32, as upstream does.
        promote = name.endswith(".mlp.gate.weight")
        data = float_array(name).astype("<f4").tobytes() if promote else read(name)
        dtype = "float32" if promote or row["dtype"] == "F32" else "bfloat16"
        write(name, data, row["shape"], dtype)
    padding = (-output.tell()) % ALIGNMENT
    output.write(b"\0" * padding)
    digest.update(b"\0" * padding)
    size = output.tell()
    output.close()
    for stream in streams.values():
        stream.close()
    (args.output / "mapped-weights.json").write_text(json.dumps(manifest, indent=2) + "\n")
    configuration = dict(schemaVersion=1, modelFamily="ming_3_tts_tiny_language",
                         activationDType="bfloat16", maximumPositions=4096,
                         normalizationEpsilon=1e-6, ropeTheta=10000, weights="mapped-weights.json")
    (args.output / "language.json").write_text(json.dumps(configuration, indent=2) + "\n")
    subprocess.run(["rsync", "-a", str(args.checkpoint / "config.json"),
                    str(args.output / "config.json")], check=True)
    provenance = dict(
        repository="inclusionAI/Ming-3.0-tts-tiny",
        revision="b170071302cb0b06435ea784787b119f40a08be8",
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        quantization="MLX affine W4/group64 routed experts; Float32 scales/biases; original BF16 other learned weights; stable FP32 router/decay buffers.",
        omitted={"model.lm_head.weight": "Original TTS consumes final hidden states; vocabulary logits are unused."},
        weights_sha256=digest.hexdigest(), bytes=size,
        versions={name: importlib.metadata.version(name) for name in ("mlx", "numpy")},
        per_projection_weight_error=quality,
        qualification="Weight packing only; native layer/trajectory and speech qualification required.",
    )
    (args.output / "conversion.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(dict(bytes=size, sha256=digest.hexdigest())), flush=True)


if __name__ == "__main__":
    main()
