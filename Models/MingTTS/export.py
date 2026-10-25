"""Export Ming 3.0 TTS 0.5B Core AI graphs and Swift runtime resources."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from safetensors import safe_open
from coreai_torch import TorchConverter, get_decomp_table

from graphs import AudioAggregator, FlowVelocity, QwenGroup, flow_schedule, qwen_inputs, time_features
from reference import REPOSITORY, REVISION, SOURCE_REPOSITORY, SOURCE_REVISION, read_weights, validate_source
from voices import builtin_voices
from checkpoint_metadata import parameter_counts


def quantize(module, inputs, precision):
    if precision == "fp16":
        return module.half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode

    config = QuantizerConfig(global_config=None, execution_mode=ExecutionMode.EAGER)
    config.set_module_type(torch.nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer = Quantizer(module.float(), config)
    quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()


def export_graph(module, functions, output, name, precision):
    converter = TorchConverter()
    module = quantize(module, functions[0][1], precision)
    rows = []
    for entry, inputs, output_names in functions:
        arguments = {key: value.half() for key, value in inputs.items()}
        start = time.perf_counter()
        program = torch.export.export(module, tuple(arguments.values()))
        program = program.run_decompositions(get_decomp_table())
        converter.add_exported_program(program, entrypoint_name=entry, input_names=list(arguments), output_names=output_names)
        rows.append(dict(name=entry, inputs={key: list(value.shape) for key, value in arguments.items()},
                         outputs=output_names))
        print(json.dumps(dict(event="authored", asset=name, entry=entry, seconds=time.perf_counter() - start)), flush=True)
        del program
        gc.collect()
    result = converter.to_coreai()
    result.optimize()
    result.save_asset(output / (name + ".aimodel"))
    del result, converter, module
    gc.collect()
    return dict(name=name, functions=rows)


def write_resources(checkpoint, source, output):
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt") as handle:
        embedding = handle.get_tensor("model.model.embed_tokens.weight")
        embedding.half().numpy().astype("<f2").tofile(output / "embeddings.f16")
        del embedding
    names = ["audio.decoder.fc1.", "audio.encoder.fc1.", "audio.encoder.fc2.",
             "audio.encoder.fc3.", "audio.encoder.cls_embed", "spk_head.",
             "flowloss.cfm.model.t_embedder."]
    state = read_weights(checkpoint, names)
    resources = {name: value for name, value in state.items() if not name.startswith("flowloss.")}
    resources["flow.time_features"] = time_features(state, flow_schedule()[:-1])
    resources["flow.timesteps"] = flow_schedule()
    descriptor, offset = {}, 0
    with (output / "resources.f32").open("wb") as stream:
        for name, tensor in resources.items():
            value = tensor.contiguous().numpy().astype("<f4")
            descriptor[name] = dict(offset=offset, count=value.size, shape=list(value.shape))
            stream.write(value.tobytes())
            offset += value.size
    (output / "resources.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        subprocess.run(["rsync", "-a", str(checkpoint / name), str(output / name)], check=True)
    frontend = output / "frontend"
    frontend.mkdir(exist_ok=True)
    for name in ("en_tn_tagger.fst", "en_tn_verbalizer.fst", "zh_tn_tagger.fst", "zh_tn_verbalizer.fst", "talker_re.json"):
        subprocess.run(["rsync", "-a", str(source / "frontend" / "talker_tn" / name), str(frontend / name)], check=True)
    subprocess.run(["rsync", "-a", str(source / "LICENSE"), str(output / "LICENSE")], check=True)
    subprocess.run(["rsync", "-a", str(checkpoint / "config.json"), str(output / "upstream-config.json")], check=True)
    notices = Path(__file__).resolve().parents[2] / "Notices"
    components = [
        ("inclusionAI/Ming-3.0-tts", "MingTTS-LICENSE.txt"),
        ("WeTextProcessing TokenParser", "MingTTSTokenParser-LICENSE.txt"),
        ("OpenFst", "OpenFst-LICENSE.txt"),
    ]
    (output / "CODE-LICENSE").write_text(
        "\n\n".join(title + "\n\n" + (notices / name).read_text() for title, name in components) + "\n"
    )
    notice = (notices / "MingTTS-NOTICE.txt").read_text()
    for _, name in components:
        notice = notice.replace(name, "CODE-LICENSE")
    (output / "NOTICE").write_text(notice)


def metadata(
    precision, reduction_channels, language_group_layers, codec_group_layers, voices, *,
    normalization="scaled-fp16", attention="repeated-kv", language_hidden_scale=0.125,
    language_normalization="bounded-fp16", language_attention=None, flow_reduction_channels=0,
    language_precision="fp16",
):
    return dict(
        schema_version=1, model_family="mingTTS", sample_rate=44100, channels=1,
        batch_attention_layout="independent-aggregator-attention",
        repository=REPOSITORY, revision=REVISION, source_repository=SOURCE_REPOSITORY,
        source_revision=SOURCE_REVISION, precision=precision, normalization=normalization, attention=attention,
        language_hidden_scale=language_hidden_scale,
        language_precision=language_precision or precision,
        language_normalization=language_normalization or normalization,
        language_attention=language_attention or attention,
        languages=["zh", "en", "de", "es", "fr", "ko", "ja"],
        builtin_voices=voices,
        hidden_size=896, layers=24, attention_heads=14, kv_heads=2,
        head_dimension=64, rope_theta=1000000, rms_norm_epsilon=1e-6,
        context_capacity=512, prefill_capacity=32, latent_dimension=64,
        latent_frame_rate=12.5, audio_patch_size=1, history_patch_size=1,
        codec_frame_capacity=32, codec_cache_capacity=64, codec_attention_window=64,
        codec_upsample_factor=4, codec_hop_length=882, codec_fft_size=3528,
        codec_padding=1323, codec_upsample_align_corners=False,
        flow_steps=10, flow_cfg_scale=2.0, flow_sigma=0.25, flow_temperature=0.0,
        flow_sway_sampling_coefficient=-1.0,
        sampling_source=SOURCE_REPOSITORY + "/blob/" + SOURCE_REVISION + "/fm/CFM.py",
        stop_probability=0.5, stop_minimum_step=4,
        text_fragment_length=50, silence_frame_seconds=0.1,
        silence_threshold=0.001, silence_tail_seconds=0.3,
        language_group_layers=language_group_layers, codec_group_layers=codec_group_layers,
        projection_reduction_channels=reduction_channels or None,
        flow_projection_reduction_channels=(reduction_channels if flow_reduction_channels is None else flow_reduction_channels) or None,
        preferred_compute_unit_kind="ane",
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "resources", "language", "aggregator", "flow", "codec", "encoder"), default="all")
    parser.add_argument("--asset", help="Author one named transformer group for a preparation probe or resume")
    parser.add_argument("--precision", choices=("fp16", "w8a16"), default="w8a16")
    parser.add_argument("--language-precision", choices=("fp16", "w8a16"), default="fp16",
                        help="Language projection weights; other families use --precision (default: fp16)")
    parser.add_argument("--reduction-channels", type=int, default=256)
    parser.add_argument("--flow-reduction-channels", type=int, default=0,
                        help="Flow projection reduction width; 0 leaves projections unsplit (default: 0)")
    parser.add_argument("--normalization", choices=("scaled-fp16", "fp32", "bounded-fp16"), default="scaled-fp16")
    parser.add_argument("--attention", choices=("repeated-kv", "per-head"), default="repeated-kv")
    parser.add_argument("--language-hidden-scale", type=float, default=0.125)
    parser.add_argument("--language-normalization", choices=("scaled-fp16", "fp32", "bounded-fp16"), default="bounded-fp16",
                        help="Language normalization arithmetic (default: bounded-fp16)")
    parser.add_argument("--language-attention", choices=("repeated-kv", "per-head"))
    parser.add_argument("--language-group-layers", type=int, default=4)
    parser.add_argument("--codec-group-layers", type=int, default=12)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4],
                        help="Independent spatial lanes for language decode, flow and aggregator")
    args = parser.parse_args()
    if args.asset is not None and args.stage not in ("language", "codec", "encoder"):
        parser.error("--asset requires a transformer-family stage")
    if args.batches != sorted(set(args.batches)) or args.batches[0] != 1 or any(b not in (1, 2, 4, 8) for b in args.batches):
        parser.error("Batches must be sorted unique values from 1,2,4,8, starting with 1")
    for count in (args.language_group_layers, args.codec_group_layers):
        if count <= 0 or 24 % count:
            parser.error("Group layers must be a positive divisor of 24")
    if not 0 < args.language_hidden_scale <= 1:
        parser.error("language-hidden-scale must be in (0, 1]")
    language_precision = args.language_precision or args.precision
    language_normalization = args.language_normalization or args.normalization
    language_attention = args.language_attention or args.attention
    if args.language_hidden_scale != 1 and language_normalization not in ("fp32", "bounded-fp16"):
        parser.error("Scaled language residuals require FP32 or bounded normalization statistics")
    if args.reduction_channels < 0 or (args.flow_reduction_channels is not None and args.flow_reduction_channels < 0):
        parser.error("Projection reduction channels must be nonnegative")
    flow_reduction = args.reduction_channels if args.flow_reduction_channels is None else args.flow_reduction_channels
    validate_source(args.source)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    spec = metadata(
        args.precision, args.reduction_channels, args.language_group_layers,
        args.codec_group_layers, builtin_voices(args.source),
        normalization=args.normalization, attention=args.attention,
        language_hidden_scale=args.language_hidden_scale,
        language_normalization=language_normalization, language_attention=language_attention,
        flow_reduction_channels=flow_reduction, language_precision=language_precision,
    )
    spec["parameter_counts"] = parameter_counts(args.checkpoint)
    spec["batch_sizes"] = args.batches
    old_path = args.output / "metadata.json"
    previous = json.loads(old_path.read_text()) if old_path.exists() else {}
    if previous:
        mismatches = {
            key: (previous.get(key), value)
            for key, value in spec.items()
            if previous.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Use a separate output directory for changed export settings: {mismatches}")
    assets = []
    if args.stage in ("all", "resources"):
        write_resources(args.checkpoint, args.source, args.output)
    if args.stage in ("all", "aggregator"):
        state = read_weights(args.checkpoint, ["linear_proj_audio."])
        module = AudioAggregator(state, args.reduction_channels, args.normalization).eval()
        entries = [("main" if b == 1 else f"main_{b}", dict(latent=torch.zeros(1, 64, b, 1)), ["hidden"])
                   for b in args.batches]
        assets.append(export_graph(module, entries, args.output, "aggregator", args.precision))
        del state, module
        gc.collect()
    if args.stage in ("all", "flow"):
        state = read_weights(args.checkpoint, ["flowloss.cfm.model."])
        module = FlowVelocity(state, flow_reduction, args.normalization).eval()
        entries = [("main" if b == 1 else f"main_{b}",
                    dict(noise=torch.zeros(1, 64, b, 1), condition=torch.zeros(1, 896, b, 1),
                         history=torch.zeros(1, 64, b, 1), time_features=torch.zeros(1, 1024, b, 1)), ["velocity"])
                   for b in args.batches]
        assets.append(export_graph(module, entries, args.output, "flow", args.precision))
        del state, module
        gc.collect()
    specifications = [
        ("language", "model.model", 24, args.language_group_layers, 512, None, [("prefill", 32), ("decode", 1)], "stop_head"),
        ("codec", "audio.decoder.decoder", 24, args.codec_group_layers, 64, 64, [("main", 32)], "audio.decoder.head.out"),
        ("encoder", "audio.encoder.encoder", 24, args.codec_group_layers, 64, 64, [("main", 32)], None),
        ("encoder-aggregator", "audio.encoder.aggregator", 4, 4, 64, 64, [("main", 40)], None),
    ]
    for family, prefix, total, count, capacity, window, functions, output_projection in specifications:
        requested = "encoder" if family.startswith("encoder") else family
        if args.stage not in ("all", requested):
            continue
        for group, start in enumerate(range(0, total, count)):
            name = f"{family}-{group}"
            if args.asset is not None and args.asset != name:
                continue
            last = start + count == total
            prefixes = [prefix + f".layers.{i}." for i in range(start, start + count)]
            if last:
                prefixes.append(prefix + ".norm.")
                if output_projection:
                    prefixes.append(output_projection + ".")
            state = read_weights(args.checkpoint, prefixes)
            module = QwenGroup(state, prefix, start, count, final_norm=last,
                               output_projection=output_projection if last else None,
                               reduction_channels=args.reduction_channels, normalization=language_normalization if family == "language" else args.normalization,
                               attention=language_attention if family == "language" else args.attention,
                               residual_scale=args.language_hidden_scale if family == "language" else 1.0).eval()
            outputs = ["hidden", "next_keys", "next_values"]
            if last and output_projection:
                outputs += ["stop_logits" if family == "language" else "spectrum"]
            entries = [(entry, qwen_inputs(positions, capacity, count, window=window), outputs)
                       for entry, positions in functions]
            if family == "language":
                entries += [(f"decode_{b}", qwen_inputs(1, capacity, count, lanes=b), outputs)
                            for b in args.batches if b != 1]
            item = export_graph(module, entries, args.output, name,
                                language_precision if family == "language" else args.precision)
            item.update(family=family, layer_start=start, layers=count, cache_capacity=capacity, window=window)
            assets.append(item)
            del state, module
            gc.collect()
    if args.asset is not None and not assets:
        parser.error("No transformer group matched --asset")
    # Stage exports update their own assets while retaining completed sibling stages.
    names = {asset["name"] for asset in assets}
    spec["assets"] = [asset for asset in previous.get("assets", []) if asset["name"] not in names] + assets
    old_path.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
