"""Compare Tiny auxiliary tensors with the dense checkpoint by exact raw bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-checkpoint", type=Path, required=True)
    parser.add_argument("--tiny-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tiny = json.loads(args.tiny_inventory.read_text())["tensors"]
    groups = {}
    dense_tensors = {}
    path = args.dense_checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        data_start = 8 + header_size
        for group in ("audio.encoder.", "audio.decoder.", "flowloss.", "linear_proj_audio."):
            old = {name for name in header if name.startswith(group)}
            new = {name for name in tiny if name.startswith(group)}
            records = []
            for name in sorted(old & new):
                target = tiny[name]
                assert "sha256" in target, "Missing Tiny raw digest: " + name
                source = header[name]
                start, end = source["data_offsets"]
                stream.seek(data_start + start)
                digest = hashlib.sha256()
                remaining = end - start
                while remaining:
                    block = stream.read(min(4 * 1024 * 1024, remaining))
                    assert block, name
                    digest.update(block)
                    remaining -= len(block)
                dense_tensors[name] = dict(shape=source["shape"], dtype=source["dtype"],
                                           sha256=digest.hexdigest(), bytes=end - start)
                records.append(dict(
                    name=name, shape_equal=source["shape"] == target["shape"],
                    dtype_equal=source["dtype"] == target["dtype"],
                    bytes_equal=digest.hexdigest() == target["sha256"],
                ))
            groups[group.rstrip(".")] = dict(
                dense_only=sorted(old - new), tiny_only=sorted(new - old),
                shared_count=len(records),
                exact_equal=sum(all(row[k] for k in ("shape_equal", "dtype_equal", "bytes_equal"))
                                for row in records),
                mismatches=[row for row in records
                            if not all(row[k] for k in ("shape_equal", "dtype_equal", "bytes_equal"))],
            )
    result = dict(dense_checkpoint=str(args.dense_checkpoint),
                  tiny_inventory=str(args.tiny_inventory), groups=groups, dense_tensors=dense_tensors)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: {k: len(v) if isinstance(v, list) else v for k, v in group.items()}
                      for name, group in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
