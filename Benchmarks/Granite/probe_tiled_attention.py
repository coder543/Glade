"""Validate the all-keys attention tile on ANE before long-recording export."""
import argparse
import asyncio
from pathlib import Path
import time

import numpy as np
import torch
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import psnr, save_json
from export_utils import export
from tiled import AttentionTile, merge_attention


async def run(args, cases, expected, total_keys):
    model = await AIModel.load(args.output / "attention.aimodel", specialization_options=
                              SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    fn = model.load_function("main")
    records, merged = [], None
    for inputs in cases:
        arrays = {name: NDArray(tensor.half().numpy()) for name, tensor in inputs.items()}
        times = []
        for index in range(4):
            start = time.perf_counter()
            result = await fn(arrays)
            if index:
                times.append(time.perf_counter() - start)
        values = tuple(torch.from_numpy(result[name].numpy().copy()).float() for name in ["output", "maximum", "mass"])
        cpu = AttentionTile()(**inputs)
        print("Tile output/statistics PSNR", [psnr(a.numpy(), b.numpy()) for a, b in zip(values, cpu)], flush=True)
        merged = values if merged is None else merge_attention(*merged, *values)
        records.append(times)
    actual = merged[0].numpy()
    report = dict(query_positions=args.queries, key_tile_positions=args.keys, total_keys=total_keys,
                  seconds=records, psnr=psnr(actual, expected), finite=bool(np.isfinite(actual).all()))
    save_json(args.output / "result.json", report)
    print(report, flush=True)
    np.save(args.output / "actual.npy", actual)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--queries", type=int, default=256)
    p.add_argument("--keys", type=int, default=4096)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(73)
    n = args.keys + args.keys // 2 + 17
    q = torch.randn(1, 2048, 1, args.queries) / 128
    k, v = (torch.randn(1, 512, 1, n) for _ in range(2))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.squeeze(2).reshape(1, 16, 128, args.queries).transpose(-1, -2),
        k.squeeze(2).reshape(1, 4, 128, n).transpose(-1, -2),
        v.squeeze(2).reshape(1, 4, 128, n).transpose(-1, -2), scale=1.0, enable_gqa=True)
    expected = expected.transpose(-1, -2).reshape(1, 2048, 1, args.queries).numpy()
    cases, manifest = [], []
    module = AttentionTile().eval()
    merged = None
    for index, start in enumerate(range(0, n, args.keys)):
        count = min(args.keys, n - start)
        mask = torch.zeros(1, args.keys, 1, 1)
        mask[:, count:] = -40000
        inputs = dict(query=q, key=torch.nn.functional.pad(k[..., start:start + count], (0, args.keys - count)),
                      value=torch.nn.functional.pad(v[..., start:start + count], (0, args.keys - count)), mask=mask)
        values = module(**inputs)
        merged = values if merged is None else merge_attention(*merged, *values)
        cases.append(inputs)
        descriptors = {}
        for name, value in inputs.items():
            filename = f"{index}-{name}.f16"
            value.half().numpy().tofile(args.output / filename)
            descriptors[name] = dict(path=filename, shape=list(value.shape))
        manifest.append(dict(function="main", inputs=descriptors))
    print("Float32 merged PSNR", psnr(merged[0].numpy(), expected), flush=True)
    np.save(args.output / "expected.npy", expected)
    save_json(args.output / "inputs.json", dict(asset=str((args.output / "attention.aimodel").resolve()), cases=manifest))
    if not args.reuse:
        export(module.half(), {name: value.half() for name, value in cases[0].items()}, args.output / "attention.aimodel",
               outputs=("output", "maximum", "mass"))
    asyncio.run(run(args, cases, expected, n))


if __name__ == "__main__":
    main()
