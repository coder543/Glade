"""Compare retained native codec tensors with original precision controls."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(path, key):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size <= 64 * 1024 * 1024:
            raise ValueError("Invalid safetensors header")
        row = json.loads(stream.read(size))[key]
        start, end = row["data_offsets"]
        stream.seek(8 + size + start)
        raw = stream.read(end - start)
    if len(raw) != end - start:
        raise ValueError("Truncated tensor")
    if row["dtype"] == "BF16":
        values = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw, dtype={"F32": "<f4", "F16": "<f2"}[row["dtype"]])
    return values.astype(np.float64).reshape(row["shape"])


def difference(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid comparison tensors")
    error = actual - expected
    return dict(count=actual.size,
                relative_rms=float(np.linalg.norm(error.reshape(-1)) / max(np.linalg.norm(expected.reshape(-1)), 1e-30)),
                maximum_absolute=float(np.abs(error).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native = json.loads(args.native.read_text())
    source = json.loads((args.source / "reference.json").read_text())
    native_tensors = Path(native["nativeTensors"])
    source_tensors = args.source / "reference.safetensors"
    if digest(native_tensors) != native["nativeTensorSHA256"]:
        raise ValueError("Native tensor hash mismatch")
    if digest(source_tensors) != source["files"]["reference.safetensors"]:
        raise ValueError("Source tensor hash mismatch")
    if native["referenceSHA256"] != source["original_reference_sha256"]:
        raise ValueError("Native and source controls use different original references")
    rows = []
    for name in ("spectrum", "waveform"):
        actual = tensor(native_tensors, name)
        for precision in ("bf16", "fp16", "fp32"):
            expected = tensor(source_tensors, f"decoder.{precision}.{name}")
            if name == "spectrum":
                expected = expected.transpose(0, 2, 1)
            rows.append(dict(component=name, source_precision=precision, **difference(actual, expected)))
    report = dict(
        purpose="Fixed-latent numerical comparison, not performance or perceptual quality.",
        native_report_sha256=digest(args.native), native_tensor_sha256=digest(native_tensors),
        source_report_sha256=digest(args.source / "reference.json"), source_tensor_sha256=digest(source_tensors),
        original_reference_sha256=native["referenceSHA256"], rows=rows,
        interpretation="Spectrum compares raw head outputs. Waveforms include each implementation's host reconstruction policy. RMS differences cannot be subtracted to separate causes.")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
