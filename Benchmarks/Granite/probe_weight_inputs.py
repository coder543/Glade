"""Test one explicit weight tensor across static Core AI projection shapes.

This is an isolated hardware experiment, not a replacement transcription path.
Numerical success alone does not establish ANE placement: retain debug info and
verify hardware intervals before adopting the approach.
"""
import argparse
import asyncio
import gc
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind
from safetensors import safe_open

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from ane import bc1s
from common import psnr, save_json


class Projection(nn.Module):
    def forward(self, hidden, weight):
        return torch.nn.functional.conv2d(hidden, weight)


async def run(asset, hidden, weight, expected, capacities):
    options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load(asset, specialization_options=options)
    (asset.parent / "debug.json").write_bytes(model._debug_infos)
    shared_weight = NDArray(weight.half().contiguous().numpy())
    records = []
    for capacity in capacities:
        fn = model.load_function(f"main_{capacity}")
        inputs = {"hidden": NDArray(torch.nn.functional.pad(hidden, (0, capacity-hidden.shape[-1])).half().contiguous().numpy()),
                  "weight": shared_weight}
        times = []
        for index in range(11):
            start = time.perf_counter()
            output = await fn(inputs)
            if index:
                times.append(time.perf_counter()-start)
        actual = output["output"].numpy()[..., :hidden.shape[-1]]
        record = dict(capacity=capacity, seconds=times, psnr=psnr(actual, expected), finite=bool(np.isfinite(actual).all()))
        print(record, flush=True)
        records.append(record)
    save_json(asset.parent / "results.json", dict(functions=model.function_names, shapes=records,
              source_bytes=sum(p.stat().st_size for p in asset.rglob('*') if p.is_file()),
              shared_weight_bytes=weight.numel()*2))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    hidden = bc1s(torch.from_numpy(np.load(args.reference / "editor_input.npy")))
    with safe_open(str(args.checkpoint / "model.safetensors"), framework="pt") as file:
        weight = file.get_tensor("language_model.model.layers.0.mlp.gate_proj.weight").float()[:, :, None, None]
    model = Projection().eval()
    expected = model(hidden, weight).numpy()
    capacities = [512, 1024]
    converter = TorchConverter()
    for capacity in capacities:
        inputs = (torch.zeros(1, weight.shape[1], 1, capacity, dtype=torch.float16), weight.half())
        ep = torch.export.export(model, inputs).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, input_names=["hidden", "weight"], output_names=["output"],
                                       entrypoint_name=f"main_{capacity}")
    program = converter.to_coreai()
    program.optimize()
    asset = args.output / "projection.aimodel"
    program.save_asset(asset)
    del program, converter
    gc.collect()
    asyncio.run(run(asset, hidden, weight, expected, capacities))


if __name__ == "__main__":
    main()
