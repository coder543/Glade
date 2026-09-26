"""Export reusable layer tiles: weights are independent of recording length."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import shutil

import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table

from ane import EditorLayer
from common import load_source, load_editor_layers, save_json
from export_utils import export
from tiled import EncoderTile, EditorProject, EditorFinish, AttentionTile, stabilize_editor


def compress(model, inputs, precision, preserve_depthwise=False, preserve_conv=()):
    model = model.eval()
    if precision == "fp16":
        return model.half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    if preserve_depthwise:
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) and module.groups > 1:
                config.set_module_name(name, None)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and any(name.endswith(".conv." + component) for component in preserve_conv):
            config.set_module_name(name, None)
    quantizer = Quantizer(model.float(), config)
    prepared = quantizer.prepare(tuple(t.float() for t in inputs.values()))
    prepared.half()
    return quantizer.finalize().half()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True, help="Validated fixed export for shared heads/projector/resources")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--precision", choices=["fp16", "w8a16"], default="fp16")
    p.add_argument("--encoder-tile", type=int, default=2400)
    p.add_argument("--encoder-start", type=int, default=0)
    p.add_argument("--encoder-stop", type=int, default=16)
    p.add_argument("--queries", type=int, default=1024)
    p.add_argument("--keys", type=int, default=512)
    p.add_argument("--editor-start", type=int, default=0)
    p.add_argument("--editor-stop", type=int, default=40)
    p.add_argument("--split-editor-files", action="store_true",
                   help="Separate disjoint project/finish weights; avoids a beta ANE INT8 multi-entry compilation failure")
    p.add_argument("--stage", choices=["all", "encoder", "editor", "attention", "resources"], default="all")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--preserve-depthwise", action="store_true", help="Keep grouped/depthwise convolution weights FP16")
    p.add_argument("--preserve-conv", nargs="*", default=["down"], choices=["up", "depth", "down"],
                   help="Keep selected Conformer convolution projections FP16 (down fixes observed M3 INT8 fusion drift)")
    args = p.parse_args()
    assert args.encoder_tile > 400 and args.encoder_tile % 200 == 0
    assert args.queries > 0 and args.keys > 0
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    width = args.encoder_tile
    if args.stage in ("all", "encoder"):
        source, _ = load_source(args.checkpoint, "encoder")
        for index in range(args.encoder_start, args.encoder_stop):
            path = args.output / f"encoder_{index}.aimodel"
            if args.reuse and path.exists():
                continue
            inputs = dict(hidden=torch.zeros(1, 160 if index == 0 else 1024, 1, width, dtype=torch.float16),
                          mask=torch.zeros(width // 200, 200, 1, 200, dtype=torch.float16),
                          valid=torch.ones(1, 1, 1, width, dtype=torch.float16),
                          importance=torch.ones(1, 1, 1, width, dtype=torch.float16))
            module = EncoderTile(source, index)
            outputs = ("output", "aux") if module.mid or module.last else ("output",)
            module = compress(module, inputs, args.precision, preserve_depthwise=args.preserve_depthwise, preserve_conv=args.preserve_conv)
            export(module, inputs, path, outputs=outputs)
            del module
            gc.collect()
        del source
        gc.collect()
    if args.stage in ("all", "editor"):
        for index in range(args.editor_start, args.editor_stop):
            path = args.output / f"editor_{index}.aimodel"
            assets = [args.output / f"editor_{index}_{name}.aimodel" for name in ("project", "finish")] if args.split_editor_files else [path]
            if args.reuse and all(asset.exists() for asset in assets):
                continue
            sources, _ = load_editor_layers(args.checkpoint, index, index + 1)
            layer = EditorLayer(sources[0])
            # The split graph exposes a down-projection accumulation that
            # overflows on M3 even when its final FP32 result is finite.
            # Fold residual factors into weights, and move exponent range
            # from the gated activation to the down weights. No clipping.
            stabilize_editor(layer)
            converter = TorchConverter()
            hidden = torch.zeros(1, 2048, 1, args.queries, dtype=torch.float16)
            for name, module, inputs, outputs in [
                ("project", EditorProject(deepcopy(layer)), dict(hidden=hidden,
                     cos=torch.ones(1, 128, 1, args.queries, dtype=torch.float16),
                     sin=torch.zeros(1, 128, 1, args.queries, dtype=torch.float16)), ["query", "key", "value"]),
                ("finish", EditorFinish(deepcopy(layer)), dict(hidden=hidden, attended=hidden.clone()), ["output"])
            ]:
                module = compress(module, inputs, args.precision)
                if args.split_editor_files:
                    export(module, inputs, args.output / f"editor_{index}_{name}.aimodel", outputs)
                    continue
                ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
                converter.add_exported_program(ep, input_names=list(inputs), output_names=outputs, entrypoint_name=name)
            if not args.split_editor_files:
                program = converter.to_coreai()
                program.optimize()
                program.save_asset(path)
                print("Saved", path, flush=True)
                del program, ep
            del converter, layer, sources, module
            gc.collect()
    if args.stage in ("all", "attention"):
        inputs = dict(query=torch.zeros(1, 2048, 1, args.queries, dtype=torch.float16),
                      key=torch.zeros(1, 512, 1, args.keys, dtype=torch.float16),
                      value=torch.zeros(1, 512, 1, args.keys, dtype=torch.float16),
                      mask=torch.zeros(1, args.keys, 1, 1, dtype=torch.float16))
        path = args.output / "attention.aimodel"
        if not (args.reuse and path.exists()):
            export(AttentionTile().eval(), inputs, path, outputs=("output", "maximum", "mass"))
    if args.stage in ("all", "resources"):
        for name in ["ctc_head.aimodel", "projector.aimodel", "editor_head.aimodel", "embeddings.f16", "tokenizer.json"]:
            destination = args.output / name
            if not destination.exists():
                source = args.base / name
                if source.is_dir():
                    shutil.copytree(source, destination)
                else:
                    shutil.copyfile(source, destination)
        metadata = json.loads((args.base / "metadata.json").read_text())
        metadata.update(layout="tiled-v1", encoder_tile=width, encoder_halo=200,
                        query_tile=args.queries, key_tile=args.keys, split_editor_assets=args.split_editor_files,
                        editor_layers_per_stage=1)
        if args.precision == "w8a16":
            metadata["preserved_conformer_convolutions"] = args.preserve_conv
            if "down" in args.preserve_conv:
                metadata["encoder_convolution_output_precision"] = "fp16"
            if args.preserve_conv:
                metadata["weight_scope"] = "INT8 convolution kernels except Conformer convolution " + ", ".join(args.preserve_conv) + "; normalization and embedding table remain FP16"
        save_json(args.output / "metadata.json", metadata)


if __name__ == "__main__":
    main()
