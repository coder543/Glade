"""Read model inventory without loading checkpoint tensor data."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct


def parameter_counts(checkpoint: Path):
    with (checkpoint / "model.safetensors").open("rb") as stream:
        length_bytes = stream.read(8)
        if len(length_bytes) != 8:
            raise ValueError("Invalid safetensors header")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if not 0 < header_length <= 64 * 1024 * 1024:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(header_length))
    components, buffers = {}, {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        count = math.prod(tensor["shape"])
        if name.endswith((".rotary_embed.inv_freq", ".istft.window")):
            buffers[name] = count
            continue
        parts = name.split(".")
        component = ".".join(parts[:2]) if parts[0] == "audio" else parts[0]
        components[component] = components.get(component, 0) + count
    total = sum(components.values())
    backbone = components["model"]
    return dict(
        backbone=backbone,
        auxiliary=total - backbone,
        total=total,
        components=components,
        excluded_buffers=buffers,
        source="Physical parameter tensors in model.safetensors; tied tensors counted once",
    )
