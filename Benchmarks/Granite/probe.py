"""Numerical and hardware probe of actual checkpoint layers (explicit opt-in)."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

from ane import Editor, ConformerBlock, bc1s, bsc
from common import load_editor_layers, load_source, psnr, save_json


async def run_asset(asset, inputs, expected, output, repeats=5):
    options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    start = time.perf_counter()
    model = await AIModel.load(asset, specialization_options=options)
    print("Specialized", time.perf_counter() - start, flush=True)
    try:
        Path(str(output) + "-debug.json").write_bytes(model._debug_infos)
    except Exception as e:
        print("Debug info:", e, flush=True)
    fn = model.load_function("main")
    arrays = {k: NDArray(v.cpu().numpy()) for k, v in inputs.items()}
    times = []
    actual = None
    for i in range(repeats + 1):
        start = time.perf_counter()
        result = await fn(arrays)
        actual = result["output"].numpy()
        elapsed = time.perf_counter() - start
        if i:
            times.append(elapsed)
        print("Run", i, elapsed, "PSNR", psnr(actual, expected), flush=True)
    save_json(str(output) + "-metrics.json", dict(seconds=times, psnr=psnr(actual, expected),
                                                finite=bool(np.isfinite(actual).all())))
    return actual


def export(module, inputs, asset, outputs=("output",), dynamic_shapes=None, static_shapes=None):
    print("Exporting", asset, flush=True)
    ep = torch.export.export(module, tuple(inputs.values()), dynamic_shapes=dynamic_shapes).run_decompositions(get_decomp_table())
    program = TorchConverter().add_exported_program(ep, input_names=list(inputs), output_names=outputs).to_coreai()
    if static_shapes:
        program.set_static_shape_config("main", static_shapes)
    program.optimize()
    program.save_asset(asset)
    print("Saved", asset, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["editor", "encoder"], required=True)
    p.add_argument("--layers", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "editor":
        layers, config = load_editor_layers(args.checkpoint, 0, args.layers)
        hidden, cos, sin = [torch.from_numpy(np.load(args.reference / f"{name}.npy"))
                            for name in ["editor_input", "rope_cos", "rope_sin"]]
        expected = hidden
        for layer in layers:
            expected = layer(expected, position_embeddings=(cos, sin))
        expected = bc1s(expected).numpy()
        model = Editor(layers).eval()
        inputs = dict(hidden=bc1s(hidden), cos=bc1s(cos), sin=bc1s(sin),
                      mask=torch.zeros(1, hidden.shape[1], 1, hidden.shape[1]))
        del layers
    else:
        source, _ = load_source(args.checkpoint, "encoder")
        features = torch.from_numpy(np.load(args.reference / "features.npy"))
        hidden = source.input_linear(features)
        layer = source.layers[0]
        c = layer.attn.context_size
        seq = torch.arange(c)
        dist = seq[:, None] - seq[None, :] + layer.attn.max_pos_emb
        expected = bc1s(layer(hidden, dist)).numpy()
        model = ConformerBlock(layer).eval()
        inputs = dict(x=bc1s(hidden), mask=torch.zeros(1, c, 1, c), valid=torch.ones(1, 1, 1, hidden.shape[1]))
        del source, layer
    actual = model(**inputs).numpy()
    score = psnr(actual, expected)
    print("Float32 reauthor PSNR", score, flush=True)
    if score < 70:
        raise RuntimeError("Reauthor parity failed")
    model.half()
    inputs = {k: v.half() for k, v in inputs.items()}
    print("Float16 reauthor PSNR", psnr(model(**inputs).numpy(), expected), flush=True)
    asset = args.output / f"{args.stage}-{args.layers}.aimodel"
    if not asset.exists():
        export(model, inputs, asset)
    del model
    gc.collect()
    asyncio.run(run_asset(asset, inputs, expected, args.output / args.stage))


if __name__ == "__main__":
    main()
