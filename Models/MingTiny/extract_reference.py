"""Expose saved source tensors as simple raw arrays for native diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new fixture directory")
    args.output.mkdir(parents=True)
    source = json.loads((args.reference / "reference.json").read_text())
    path = args.reference / "reference.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["files"][path.name]:
        raise ValueError("Original reference hash does not match")
    tensors = {}
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size <= 64 * 1024 * 1024:
            raise ValueError("Invalid safetensors header")
        header = json.loads(stream.read(size))
        for name, row in header.items():
            if name == "__metadata__":
                continue
            start, end = row["data_offsets"]
            stream.seek(8 + size + start)
            data = stream.read(end - start)
            if len(data) != end - start:
                raise ValueError(f"Truncated source tensor {name}")
            source_dtype = row["dtype"]
            if source_dtype == "BF16":
                data = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4").tobytes()
                dtype, suffix = "float32", "f32"
            else:
                dtype, suffix = {"F32": ("float32", "f32"), "I64": ("int64", "i64"),
                                 "I32": ("int32", "i32"), "BOOL": ("bool", "bool")}[source_dtype]
            filename = name + "." + suffix
            (args.output / filename).write_bytes(data)
            tensors[name] = dict(path=filename, shape=row["shape"], dtype=dtype,
                                 original_dtype=source_dtype,
                                 sha256=hashlib.sha256(data).hexdigest())
    report = {key: source[key] for key in (
        "repository", "revision", "source_revision", "task", "voice", "text", "seed",
        "sampler", "moe_backend", "runtime_state_dtype", "stopped", "prompt_token_count",
        "prompt_latent_steps", "latent_shape", "waveform_shape", "sample_rate", "versions")}
    for key in ("reference_audio_sha256", "reference_transcript", "audio_loader",
                "runtime_environment", "source_files", "checkpoint_config_sha256"):
        if key in source:
            report[key] = source[key]
    report.update(schema_version=1, tensors=tensors,
                  original_reference_sha256=hashlib.sha256(
                      (args.reference / "reference.json").read_bytes()).hexdigest(),
                  conversion="BF16 source tensors expanded exactly to Float32; all other bytes unchanged.")
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(tensors=len(tensors), directory=str(args.output))))


if __name__ == "__main__":
    main()
