"""Retain exact original Euler transitions for model-free Swift regression."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())

    def values(name):
        tensor = report["tensors"][name]
        data = (args.reference / tensor["path"]).read_bytes()
        assert tensor["dtype"] == "float32"
        assert hashlib.sha256(data).hexdigest() == tensor["sha256"]
        return list(struct.unpack("<" + "f" * (len(data) // 4), data))

    def float32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    cases = []
    for latent in range(3):
        for step in (0, 1, 9):
            prefix = f"step{latent}.flow.call{step}"
            raw = values(prefix + ".output")
            assert report["tensors"][prefix + ".output"]["shape"] == [2, 3, 64]
            current = values(prefix + ".input.1")[0]
            if step == 9:
                following = 1.0
                expected = values(f"step{latent}.flow.latent.0")
            else:
                following = values(f"step{latent}.flow.call{step + 1}.input.1")[0]
                expected = values(f"step{latent}.flow.call{step + 1}.input.0")[:64]
            cases.append(dict(
                latent=latent, step=step, state=values(prefix + ".input.0")[:64],
                conditional=raw[128:192], unconditional=raw[320:384],
                delta=float32(following - current), expected=expected))
    args.output.write_text(json.dumps(dict(
        original_reference_sha256=report["original_reference_sha256"],
        source_revision=report["source_revision"],
        purpose="Exact BF16 CFG/increment, FP32 state updates from original PyTorch execution.",
        cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    main()
