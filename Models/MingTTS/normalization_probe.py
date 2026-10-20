"""Export tiny real-input RMSNorm controls without attention or projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from export import export_graph
from graphs import RMSNorm
from reference import REVISION, SOURCE_REVISION, channels_first, read_weights


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", choices=("bounded-fp16", "fp32"), default="bounded-fp16")
    args = parser.parse_args()
    torch.set_num_threads(2)
    reference = json.loads((args.prompt_reference / "prompt-reference.json").read_text())
    if reference["revision"] != REVISION or reference["source_revision"] != SOURCE_REVISION:
        raise ValueError("Prompt reference does not match the source checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / "fixture"
    fixture.mkdir(exist_ok=True)
    rows, assets = [], []
    cases = [
        ("initial", "hidden_0", "model.model.layers.0.input_layernorm.weight"),
        ("outlier", "hidden_3", "model.model.layers.3.input_layernorm.weight"),
        ("final", "hidden_24", "model.model.norm.weight"),
    ]
    for label, tensor_name, weight_name in cases:
        spec = reference["tensors"][tensor_name]
        raw = np.fromfile(args.prompt_reference / spec["path"], dtype="<f4").copy()
        hidden = torch.from_numpy(raw).reshape(spec["shape"])
        weight = read_weights(args.checkpoint, [weight_name])[weight_name]
        module = RMSNorm(
            weight, epsilon=1e-6 * 0.125**2, statistics_precision=args.normalization
        ).eval()
        name = f"norm-{label}"
        assets.append(export_graph(
            module, [("main", dict(hidden=torch.zeros(1, 896, 1, 32)), ["normalized"])],
            args.output, name, "fp16",
        ))
        # export_graph converts the supplied module to half precision.
        expected_module = RMSNorm(
            weight, epsilon=1e-6 * 0.125**2, statistics_precision="fp32"
        ).eval()
        for offset in range(0, hidden.shape[1], 32):
            active = min(32, hidden.shape[1] - offset)
            value = torch.zeros(1, 896, 1, 32)
            value[..., :active] = channels_first(hidden[:, offset:offset + active]) * 0.125
            value = value.half()
            expected = expected_module(value.float())
            input_path = f"{name}-{offset}-input.f16"
            output_path = f"{name}-{offset}-expected.f32"
            value.contiguous().numpy().astype("<f2").tofile(fixture / input_path)
            expected.contiguous().numpy().astype("<f4").tofile(fixture / output_path)
            rows.append(dict(
                asset=name, function="main", prompt_offset=offset,
                inputs=dict(hidden=dict(path=input_path, shape=list(value.shape))),
                # Include the padded zero rows in this comparison deliberately.
                outputs=dict(normalized=dict(path=output_path, shape=list(expected.shape))),
            ))
    (args.output / "reference.json").write_text(json.dumps(dict(
        source_revision=SOURCE_REVISION, revision=REVISION,
        normalization=args.normalization, language_hidden_scale=0.125, stages=rows,
    ), indent=2) + "\n")
    (args.output / "metadata.json").write_text(json.dumps(dict(
        diagnostic_kind="rms_normalization",
        source_revision=SOURCE_REVISION, revision=REVISION,
        preferred_compute_unit_kind="ane",
        normalization=args.normalization, language_hidden_scale=0.125,
        assets=assets,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
