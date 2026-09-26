"""Explicit model diagnostic: locate quantization/export overflow by editor layer."""
import argparse
import asyncio
import gc
from pathlib import Path

import numpy as np
import torch
from torch import nn
from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from ane import Editor, bc1s
from common import load_editor_layers, psnr, save_json
from export_utils import export


class EditorOutputs(Editor):
    def forward(self, hidden, cos, sin, mask):
        outputs = []
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, mask)
            outputs.append(hidden)
        return tuple(outputs)


async def run(asset, inputs, expected, names):
    options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load(asset, specialization_options=options)
    fn = model.load_function("main")
    outputs = await fn({k: NDArray(v.numpy()) for k, v in inputs.items()})
    report = {}
    for name, reference in zip(names, expected):
        actual = outputs[name].numpy()
        finite = np.isfinite(actual)
        report[name] = dict(nonfinite=int((~finite).sum()), psnr=psnr(actual, reference),
                            finite_max=float(np.abs(actual[finite]).max()))
        np.save(asset.parent / (name + ".npy"), actual)
        print(name, report[name], flush=True)
    save_json(asset.parent / "quality.json", report)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--down-input-scale", type=float, default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    layers, _ = load_editor_layers(args.checkpoint, 0, args.layers)
    model = EditorOutputs(layers).eval().half().float()
    del layers
    for layer in model.layers:
        layer.mlp_input_scale *= args.down_input_scale
        layer.down.weight.data /= args.down_input_scale
    values = [bc1s(torch.from_numpy(np.load(args.reference / (name + ".npy"))))
              for name in ["editor_input", "rope_cos", "rope_sin"]]
    length, capacity = values[0].shape[-1], 512
    values = [torch.nn.functional.pad(v, (0, capacity - length)) for v in values]
    mask = torch.zeros(1, capacity, 1, capacity)
    mask[:, length:] = -40000
    inputs = dict(zip(["hidden", "cos", "sin", "mask"], values + [mask]))
    expected = [v.numpy() for v in model(**inputs)]
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer = Quantizer(model, config)
    prepared = quantizer.prepare(tuple(inputs.values()))
    for i, (actual, reference) in enumerate(zip(prepared(**inputs), expected)):
        print("Prepared", i, psnr(actual.numpy(), reference), flush=True)
    prepared.half()
    finalized = quantizer.finalize().half()
    inputs = {k: v.half() for k, v in inputs.items()}
    names = [f"layer_{i}" for i in range(args.layers)]
    asset = args.output / "editor.aimodel"
    export(finalized, inputs, asset, names)
    del finalized, prepared, quantizer, model
    gc.collect()
    asyncio.run(run(asset, inputs, expected, names))


if __name__ == "__main__":
    main()
