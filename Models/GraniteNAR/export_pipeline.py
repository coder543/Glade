"""Export bounded Core AI components from the pinned checkpoint.

No model files are placed in the source repository. Run stages sequentially to
keep conversion memory below the memory of a full uncompressed checkpoint.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors import safe_open

from ane import Encoder, Editor, EditorLayer, Projector, GreedyHead, bc1s
from common import load_source, load_editor_layers, source_types, REVISION, save_json
from export_utils import export


def encoder_inputs(frames, actual=None):
    if frames % 200 or frames % 4:
        raise ValueError("Encoder shape must be a multiple of 200")
    actual = frames if actual is None else actual
    valid = (torch.arange(frames) < actual).to(torch.float16).reshape(1, 1, 1, frames)
    mask = (1 - valid.reshape(frames // 200, 200, 1, 1)) * -40000
    return dict(features=torch.zeros(1, 160, 1, frames, dtype=torch.float16),
                attention_mask=mask.expand(-1, -1, 1, 200).contiguous(), valid=valid)


def editor_inputs(positions):
    return dict(hidden=torch.zeros(1, 2048, 1, positions, dtype=torch.float16),
                cos=torch.ones(1, 128, 1, positions, dtype=torch.float16),
                sin=torch.zeros(1, 128, 1, positions, dtype=torch.float16),
                mask=torch.zeros(1, positions, 1, positions, dtype=torch.float16))


def shape_specializations(name, inputs, frame_buckets, position_buckets):
    """Compile whole-context shapes sharing the same source weights."""
    dynamic, static = None, None
    if name in ("encoder", "projector") and frame_buckets:
        multiple = 200 if name == "encoder" else 15
        blocks = torch.export.Dim(name + "_blocks", min=1, max=max(frame_buckets) // multiple)
        frames = multiple * blocks
        dynamic = {key: {3: frames} for key in inputs}
        if name == "encoder":
            dynamic["attention_mask"] = {0: blocks}
        static = {}
        for capacity in frame_buckets:
            shapes = {key: (1, value.shape[1], 1, capacity) for key, value in inputs.items()}
            if name == "encoder":
                shapes["attention_mask"] = (capacity // 200, 200, 1, 200)
            static[f'"{capacity}"'] = shapes
    elif name.startswith("editor_") and name != "editor_head" and position_buckets:
        positions = torch.export.Dim("editor_positions", min=8, max=max(position_buckets))
        dynamic = {key: {3: positions} for key in inputs}
        dynamic["mask"] = {1: positions, 3: positions}
        static = {f'"{capacity}"': {
            key: (1, capacity if key == "mask" else value.shape[1], 1, capacity)
            for key, value in inputs.items()} for capacity in position_buckets}
    return dynamic, static


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=1200)
    p.add_argument("--positions", type=int, default=512)
    p.add_argument("--frame-buckets", type=int, nargs="+", help="Whole-recording encoder/projector shapes (multiples of 600)")
    p.add_argument("--position-buckets", type=int, nargs="+", help="Whole-context editor shapes")
    p.add_argument("--stage", default="all", choices=["all", "encoder", "projector", "editor", "heads", "resources"])
    p.add_argument("--reuse", action="store_true", help="Explicitly reuse existing exports from this source version")
    p.add_argument("--editor-start", type=int, default=0, choices=range(0, 40, 8))
    p.add_argument("--precision", choices=["fp16", "w8a16", "w8a8"], default="fp16")
    p.add_argument("--calibration", type=Path, nargs="+", default=[])
    args = p.parse_args()
    if args.precision == "w8a8" and not args.calibration:
        p.error("W8A8 requires representative --calibration reference directories")
    if args.frame_buckets:
        args.frame_buckets = sorted(set(args.frame_buckets))
        if any(n <= 0 or n % 600 for n in args.frame_buckets) or args.frames not in args.frame_buckets:
            p.error("Frame buckets must be positive multiples of 600 and include --frames")
    if args.position_buckets:
        args.position_buckets = sorted(set(args.position_buckets))
        if any(n < 32 or n % 32 for n in args.position_buckets) or args.positions not in args.position_buckets:
            p.error("Position buckets must be positive multiples of 32 and include --positions")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, model, inputs, outputs=("output",)):
        asset = args.output / (name + ".aimodel")
        dynamic_shapes, static_shapes = shape_specializations(name, inputs, args.frame_buckets, args.position_buckets)
        if not (args.reuse and asset.exists()):
            model = model.eval().half()
            if args.precision != "fp16":
                from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
                # W8A16 ANE convolution can overflow its intermediate before
                # applying the weight scale. Move an exact power of two from
                # the MLP activation into the weights. This leaves both the
                # mathematical product and per-channel INT8 codes unchanged.
                for layer in model.modules():
                    if isinstance(layer, EditorLayer):
                        layer.mlp_input_scale /= 256
                        layer.down.weight.data *= 256
                # Keep normalization scales and other small, sensitive
                # parameters floating point. Quantize projection kernels.
                config = QuantizerConfig(global_config=None)
                config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
                if args.precision == "w8a8":
                    from coreai_opt.quantization.spec import QuantizationSpec, PerTensorGranularity
                    # INT8 inputs to dense/depthwise convolutions; attention,
                    # normalization, residuals, and graph I/O remain FP16.
                    # The scope is recorded explicitly in the bundle metadata.
                    activations = QuantizationSpec(dtype=torch.int8, qscheme="symmetric",
                                                   granularity=PerTensorGranularity(),
                                                   qparam_calculator_cls="global_minmax")
                    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig(
                        op_input_spec={0: activations}, op_output_spec=None,
                        op_state_spec=ModuleQuantizerConfig.presets.w8(axis=0).op_state_spec))
                # prepare() evaluates a real forward pass. CPU FP16 convolutions
                # on this Mac are much slower than FP32. Observe in FP32, then
                # restore FP16 before finalize chooses deployment dtypes.
                model.float()
                quantizer = Quantizer(model, config)
                print("Preparing quantization", name, args.precision, flush=True)
                prepared = quantizer.prepare(tuple(value.float() for value in inputs.values()), dynamic_shapes=dynamic_shapes)
                if args.precision == "w8a8":
                    from calibration import stage_inputs
                    prepared.float()
                    with quantizer.calibration_mode():
                        for index, batch in enumerate(stage_inputs(name, inputs, args.calibration)):
                            prepared(*batch.values())
                            print("Calibrated", name, index + 1, flush=True)
                prepared.half()
                print("Finalizing quantization", name, flush=True)
                # finalize() creates new floating-point scale buffers; cast
                # those too so constexpr dequantization produces FP16 weights.
                model = quantizer.finalize().half()
            export(model, inputs, asset, outputs, dynamic_shapes=dynamic_shapes, static_shapes=static_shapes)

    if args.stage in ("all", "encoder"):
        source, config = load_source(args.checkpoint, "encoder")
        model = Encoder(source, config.encoder_layer_indices)
        del source
        save("encoder", model, encoder_inputs(args.frames), ("multi", "pooled"))
        del model
        gc.collect()

    if args.stage in ("all", "projector"):
        source, _ = load_source(args.checkpoint, "projector")
        model = Projector(source)
        del source
        save("projector", model, dict(multi=torch.zeros(1, 4096, 1, args.frames, dtype=torch.float16),
                                      valid=torch.ones(1, 1, 1, args.frames, dtype=torch.float16)))
        del model
        gc.collect()

    if args.stage in ("all", "editor"):
        for start in range(args.editor_start, 40, 8):
            layers, _ = load_editor_layers(args.checkpoint, start, start + 8)
            model = Editor(layers)
            del layers
            save(f"editor_{start}", model, editor_inputs(args.positions))
            del model
            gc.collect()

    if args.stage in ("all", "heads"):
        mod, config = source_types(args.checkpoint)
        with safe_open(str(args.checkpoint / "model.safetensors"), framework="pt") as f:
            for name, key, channels, norm in [
                ("ctc_head", "encoder.out_bpe", 1024, None),
                ("editor_head", "language_model.model.embed_tokens", 2048,
                 mod.GraniteSpeechNarRMSNorm(2048, eps=config.text_config.rms_norm_eps))
            ]:
                source = nn.Linear(channels, config.text_config.vocab_size, bias=norm is None, device="meta")
                source.weight = nn.Parameter(f.get_tensor(key + ".weight").float())
                if norm is None:
                    source.bias = nn.Parameter(f.get_tensor(key + ".bias").float())
                else:
                    norm.weight = nn.Parameter(f.get_tensor("language_model.model.norm.weight").float())
                model = GreedyHead(source, norm=norm)
                del source, norm
                # Fixed 32-position batches bound logits scratch independently of utterance length.
                save(name, model, dict(hidden=torch.zeros(1, channels, 1, 32, dtype=torch.float16)), ("scores", "indices"))
                del model
                gc.collect()

    if args.stage in ("all", "resources"):
        import shutil
        with safe_open(str(args.checkpoint / "model.safetensors"), framework="pt") as f:
            embeddings = f.get_tensor("language_model.model.embed_tokens.weight").half().numpy()
            embeddings.tofile(args.output / "embeddings.f16")
        shutil.copyfile(args.checkpoint / "tokenizer.json", args.output / "tokenizer.json")
        config = json.loads((args.checkpoint / "config.json").read_text())
        save_json(args.output / "metadata.json", dict(format_version=1, repository="ibm-granite/granite-speech-4.1-2b-nar",
                  revision=REVISION, export_version=2, sample_rate=16000, encoder_frames=args.frames, editor_positions=args.positions,
                  encoder_frame_buckets=args.frame_buckets, editor_position_buckets=args.position_buckets,
                  head_positions=32, vocabulary_partition=2048, editor_layers_per_stage=8,
                  weight_precision="fp16" if args.precision == "fp16" else "int8",
                  activation_precision="int8" if args.precision == "w8a8" else "fp16",
                  activation_scope="convolution inputs" if args.precision == "w8a8" else "all",
                  weight_scope="convolution kernels; normalization and embedding table remain FP16",
                  calibration=[str(path) for path in args.calibration], config=config))


if __name__ == "__main__":
    main()
