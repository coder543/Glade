"""Keep representative upstream speaker-frontend values in model-free tests."""

import argparse
import json
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "speaker-reference.json").read_text())

    def values(key):
        spec = report["tensors"][key]
        data = (args.reference / spec["file"]).read_bytes()
        import hashlib
        assert hashlib.sha256(data).hexdigest() == spec["sha256"]
        return struct.unpack("<" + "f" * (len(data) // 4), data)

    cases = []
    for row in report["cases"]:
        resampled = values(row["resampled"])
        features = values(row["centered_fbank"])
        frames = len(features) // 80
        positions = sorted(set(
            list(range(12)) + list(range(0, len(resampled), 1024))
            + list(range(len(resampled) - 12, len(resampled)))))
        selected_frames = [0, 1, 34, 100, frames - 2, frames - 1]
        cases.append(dict(
            rate=row["sample_rate"], channels=row["channels"],
            samples=report["tensors"][row["input"]]["shape"][1],
            resampled_count=len(resampled), feature_frames=frames,
            resampled=[dict(index=i, value=resampled[i]) for i in positions],
            features=[dict(frame=i, values=list(features[i * 80:(i + 1) * 80])) for i in selected_frames]))
    result = dict(
        source_revision=report["source_revision"], versions=report["versions"],
        signal="speaker_reference.py deterministic chirp plus tone and stereo offset",
        cases=cases)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
