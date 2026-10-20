"""Check FLA's mathematical recurrence against captured chunk-kernel outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
from fla.ops.kda.naive import naive_recurrent_kda
from safetensors.torch import load_file


def run(reference: Path, output: Path):
    torch.set_num_threads(2)
    tensors = load_file(reference / "reference.safetensors", device="cpu")
    rows = []

    def error(actual, expected):
        numerator = (actual.float() - expected.float()).square().sum()
        denominator = expected.float().square().sum().clamp_min(1e-30)
        return float((numerator / denominator).sqrt())

    def normalize(value):
        scaled = value.float() * torch.rsqrt(value.float().square().sum(-1, keepdim=True) + 1e-6)
        return scaled.to(value.dtype)

    for layer in (0, 1):
        carried = None
        for step in range(3):
            prefix = f"step{step}.layer{layer}.kda"

            def value(name):
                return tensors[prefix + ".input." + name]

            q, k, v = normalize(value("q")), normalize(value("k")), value("v")
            decay = -5 * torch.sigmoid(
                value("A_log").exp().view(16, 1)
                * (value("g").float() + value("dt_bias").view(16, 128)))
            isolated, state = naive_recurrent_kda(
                q, k, v, decay, value("beta"),
                initial_state=value("initial_state") if step else None, output_final_state=True)
            sequential, carried = naive_recurrent_kda(
                q, k, v, decay, value("beta"),
                initial_state=carried, output_final_state=True)
            row = dict(
                layer=layer, step=step,
                isolated_output_rms=error(isolated, tensors[prefix + ".output.0"]),
                isolated_state_rms=error(state, tensors[prefix + ".output.1"]),
                carried_output_rms=error(sequential, tensors[prefix + ".output.0"]),
                carried_state_rms=error(carried, tensors[prefix + ".output.1"]))
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = dict(
        method="FLA naive_recurrent_kda on CPU against captured upstream chunk_kda",
        referenceSHA256=hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest(),
        tensorSHA256=hashlib.sha256((reference / "reference.safetensors").read_bytes()).hexdigest(),
        versions={name: importlib.metadata.version(name) for name in ("torch", "fla-core")},
        rows=rows)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.output)
