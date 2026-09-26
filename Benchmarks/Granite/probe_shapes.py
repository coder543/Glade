"""Check whole-context shape specializations on an actual editor layer."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from ane import Editor, bc1s
from common import load_editor_layers, psnr, save_json
from export_pipeline import shape_specializations
from export_utils import export
from coreai_torch import TorchConverter, get_decomp_table


async def run(asset, values, expected, capacities):
    start = time.perf_counter()
    model = await AIModel.load(asset, specialization_options=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    load = time.perf_counter() - start
    print("Functions", model.function_names, "load", load, flush=True)
    (asset.parent / "debug.json").write_bytes(model._debug_infos)
    records = []
    for capacity in capacities:
        fn = model.load_function(f"main_{capacity}")
        inputs = padded(values, capacity)
        arrays = {k: NDArray(v.half().contiguous().numpy()) for k, v in inputs.items()}
        times = []
        for index in range(6):
            begin = time.perf_counter()
            outputs = await fn(arrays)
            if index:
                times.append(time.perf_counter() - begin)
        actual = outputs["output"].numpy()[..., :values[0].shape[-1]]
        entry = dict(capacity=capacity, seconds=times, psnr=psnr(actual, expected), finite=bool(np.isfinite(actual).all()))
        records.append(entry)
        print(entry, flush=True)
    save_json(asset.parent / "shapes.json", dict(load_seconds=load, functions=model.function_names, shapes=records))


def padded(values, capacity):
    length = values[0].shape[-1]
    tensors = [torch.nn.functional.pad(v, (0, capacity - length)) for v in values]
    mask = torch.zeros(1, capacity, 1, capacity)
    mask[:, length:] = -40000
    return dict(zip(["hidden", "cos", "sin", "mask"], tensors + [mask]))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--capacities", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--mode", choices=["enumerated", "static"], default="enumerated")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--export-only", action="store_true", help="Measure source asset storage without compiling or running every shape")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    layers, _ = load_editor_layers(args.checkpoint, 0, 1)
    model = Editor(layers).eval()
    values = [bc1s(torch.from_numpy(np.load(args.reference / (name + ".npy"))))
              for name in ["editor_input", "rope_cos", "rope_sin"]]
    length = values[0].shape[-1]
    expected = model(*values, torch.zeros(1, length, 1, length)).numpy()
    np.save(args.output / "expected.npy", expected)
    inputs = {k: v.half() for k, v in padded(values, args.capacities[0]).items()}
    dynamic, static = shape_specializations("editor_0", inputs, None, args.capacities)
    asset = args.output / "editor.aimodel"
    cases = []
    for capacity in ([] if args.export_only else args.capacities):
        descriptors = {}
        for name, tensor in padded(values, capacity).items():
            filename = f"{capacity}-{name}.f16"
            tensor.half().contiguous().numpy().tofile(args.output / filename)
            descriptors[name] = dict(path=filename, shape=list(tensor.shape))
        cases.append(dict(function=f"main_{capacity}", inputs=descriptors))
    save_json(args.output / "inputs.json", dict(asset=str(asset.resolve()), cases=cases))
    if not (args.reuse and asset.exists()):
        if args.mode == "enumerated":
            export(model.half(), inputs, asset, dynamic_shapes=dynamic, static_shapes=static)
        else:
            converter = TorchConverter()
            for capacity in args.capacities:
                tensors = {k: v.half() for k, v in padded(values, capacity).items()}
                ep = torch.export.export(model.half(), tuple(tensors.values())).run_decompositions(get_decomp_table())
                converter.add_exported_program(ep, input_names=list(tensors), output_names=["output"],
                                               entrypoint_name=f"main_{capacity}")
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(asset)
    del layers, model
    gc.collect()
    if args.export_only:
        report = dict(capacities=args.capacities, count=len(args.capacities),
                      source_bytes=sum(p.stat().st_size for p in asset.rglob("*") if p.is_file()),
                      scope="Actual Granite editor layer; exported source only, excludes compilation and driver caches")
        save_json(args.output / "storage.json", report)
        print(report, flush=True)
        return
    asyncio.run(run(asset, values, expected, args.capacities))


if __name__ == "__main__":
    main()
