"""Extract the recorded upstream AR trajectory without running a model."""

import argparse
import json
from pathlib import Path
import struct


def read_tensor(path, name):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        spec = header[name]
        start, end = spec["data_offsets"]
        stream.seek(8 + size + start)
        data = stream.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"Truncated tensor {name}")
    return spec, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads((args.generation / "reference.json").read_text())

    def emit(path, tensor, filename):
        spec, payload = read_tensor(path, tensor)
        if spec["dtype"] == "BF16":
            payload = b"".join(
                struct.pack("<I", value[0] << 16) for value in struct.iter_unpack("<H", payload)
            )
        elif spec["dtype"] != "F32":
            raise ValueError(f"Expected floating-point tensor, got {spec['dtype']}")
        (args.generation / filename).write_bytes(payload)
        return dict(path=filename, shape=spec["shape"], dtype="float32")

    prompt = args.generation / "prompt.safetensors"
    spec, payload = read_tensor(prompt, "input_ids")
    if spec["dtype"] != "I64":
        raise ValueError("Expected Int64 prompt IDs")
    ids = [value[0] for value in struct.iter_unpack("<q", payload)]
    result = dict(
        schema_version=1, text=record["text"], language=record["language"],
        voice=record["voice"], repository=record["repository"], revision=record["revision"],
        source_revision=record["source_revision"],
        prompt=dict(ids=ids, embeddings=emit(prompt, "input_embeddings", "prompt-embeddings.f32")),
        steps=[],
    )
    for index in range(3):
        path = args.generation / f"step-{index}.safetensors"
        row = dict(index=index)
        for name in ("condition", "history", "noise", "sde_noise", "latent"):
            row[name] = emit(path, name, f"step-{index}-{name}.f32")
        result["steps"].append(row)
    result["stop_head"] = {
        name: emit(args.checkpoint / "model.safetensors", "stop_head." + name, "stop-head-" + name + ".f32")
        for name in ("weight", "bias")
    }
    (args.generation / "language-reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(prompt_positions=len(ids), recorded_steps=len(result["steps"]))))


if __name__ == "__main__":
    main()
