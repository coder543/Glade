"""Read exact sharded tensor shapes/counts and optional component byte digests."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct


def component(name):
    if name.startswith("audio.encoder."):
        return "audio.encoder"
    if name.startswith("audio.decoder."):
        return "audio.decoder"
    return name.split(".", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--digest-prefix", action="append", default=[])
    args = parser.parse_args()
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    rows = {}
    groups = defaultdict(lambda: dict(tensor_count=0, elements=0, bytes=0))
    for shard in shards:
        path = args.checkpoint / shard
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            assert len(length_bytes) == 8, shard
            header_size = struct.unpack("<Q", length_bytes)[0]
            header = json.loads(stream.read(header_size))
            data_start = 8 + header_size
            for name, tensor in header.items():
                if name == "__metadata__":
                    continue
                assert name not in rows and index["weight_map"][name] == shard
                count = math.prod(tensor["shape"])
                start, end = tensor["data_offsets"]
                width = {"BF16": 2, "F32": 4}[tensor["dtype"]]
                assert end - start == width * count
                assert 0 <= start <= end and data_start + end <= path.stat().st_size
                group = groups[component(name)]
                group["tensor_count"] += 1
                group["elements"] += count
                group["bytes"] += end - start
                row = dict(shape=tensor["shape"], dtype=tensor["dtype"], elements=count,
                           bytes=end - start, shard=shard, data_offset=data_start + start)
                if any(name.startswith(prefix) for prefix in args.digest_prefix):
                    digest = hashlib.sha256()
                    stream.seek(data_start + start)
                    remaining = end - start
                    while remaining:
                        block = stream.read(min(4 * 1024 * 1024, remaining))
                        assert block, name
                        digest.update(block)
                        remaining -= len(block)
                    row["sha256"] = digest.hexdigest()
                rows[name] = row
    assert set(rows) == set(index["weight_map"])
    elements = sum(row["elements"] for row in rows.values())
    size = sum(row["bytes"] for row in rows.values())
    assert elements == index["metadata"]["parameter_count"]
    assert size == index["metadata"]["total_size"]
    # These are named registered buffers in the pinned upstream modules. Keep
    # physical element counts distinct until the loaded parameter inventory
    # independently confirms the parameter/buffer classification.
    buffers = {name: row["elements"] for name, row in rows.items()
               if name.endswith((".rotary_embed.inv_freq", ".gate.expert_bias", ".istft.window"))}
    result = dict(
        repository="inclusionAI/Ming-3.0-tts-tiny",
        revision="b170071302cb0b06435ea784787b119f40a08be8",
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        physical_elements=elements, physical_bytes=size,
        known_persistent_buffers=buffers,
        parameter_elements_excluding_known_buffers=elements - sum(buffers.values()),
        components=dict(groups), tensors=rows,
        note="Header inventory; component totals include persistent buffers. Tensor digests cover raw source dtype bytes.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("tensors", "known_persistent_buffers")}, indent=2))


if __name__ == "__main__":
    main()
