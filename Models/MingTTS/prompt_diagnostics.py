"""Isolate Ming language precision on a recorded, real text prompt.

The reference phase runs the pinned Transformers model and captures every layer,
then writes graph-ready group fixtures at the exported 32-position shape. The
simulation phase uses the same source weights with Glade's graph math. Optional
W8 simulation uses the actual exporter quantizer, not an approximate quantizer.
Neither phase is a throughput benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from graphs import QwenGroup, qwen_inputs
from reference import (
    REPOSITORY,
    REVISION,
    SOURCE_REVISION,
    channels_first,
    install_source_path,
    read_weights,
    relative_rms,
)


def tensor_file(directory, name, value):
    value = value.detach().cpu().float().contiguous()
    path = name + ".f32"
    value.numpy().astype("<f4").tofile(directory / path)
    return dict(path=path, shape=list(value.shape))


def read_tensor(directory, spec):
    values = np.fromfile(directory / spec["path"], dtype="<f4").copy()
    return torch.from_numpy(values).reshape(spec["shape"])


def release(device):
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def normalization_statistics(value):
    # ANE FP16 kernels may flush these subnormal mean-square values to zero.
    means = (value.float() * 0.25).square().mean(dim=-1)
    return dict(
        minimum=float(means.min()),
        maximum=float(means.max()),
        final_position=float(means.flatten()[-1]),
        below_fp16_normal=int((means < torch.finfo(torch.float16).tiny).sum()),
        positions=means.numel(),
    )


def graph_fixtures(directory, hidden, final_hidden, keys, values, stop_state, residual_scale=1.0):
    fixture = directory / "fixture"
    fixture.mkdir(exist_ok=True)
    count = hidden[0].shape[1]
    rows = []
    for group, start in enumerate((0, 12)):
        for offset in range(0, count, 32):
            active = min(32, count - offset)
            inputs = qwen_inputs(32, 512, 12, offset=offset, past=offset)
            inputs["hidden"][..., :active] = channels_first(hidden[start][:, offset:offset + active]) * residual_scale
            inputs["keys"][..., :offset] = keys[:, start * 128:(start + 12) * 128, :, :offset]
            inputs["values"][..., :offset] = values[:, start * 128:(start + 12) * 128, :, :offset]
            expected_hidden = final_hidden if group else hidden[12]
            outputs = {
                "hidden": channels_first(expected_hidden[:, offset:offset + active]) * (1.0 if group else residual_scale),
                "next_keys": keys[:, start * 128:(start + 12) * 128, :, offset:offset + active],
                "next_values": values[:, start * 128:(start + 12) * 128, :, offset:offset + active],
            }
            if group:
                logits = torch.nn.functional.linear(
                    expected_hidden[:, offset:offset + active],
                    stop_state["stop_head.weight"], stop_state["stop_head.bias"],
                )
                outputs["stop_logits"] = channels_first(logits)
            row = dict(
                asset=f"language-{group}", function="prefill", inputs={}, outputs={},
                prompt_offset=offset, active_positions=active,
            )
            tag = f"language-{group}-prefill-{offset}"
            for name, value in inputs.items():
                path = f"{tag}-{name}.f16"
                value.half().contiguous().numpy().astype("<f2").tofile(fixture / path)
                row["inputs"][name] = dict(path=path, shape=list(value.shape))
            for name, value in outputs.items():
                padded = torch.zeros(*value.shape[:-1], 32)
                padded[..., :active] = value
                spec = tensor_file(fixture, f"{tag}-{name}-expected", padded)
                spec["active_positions"] = active
                row["outputs"][name] = spec
            rows.append(row)
    (directory / "reference.json").write_text(json.dumps(dict(
        repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
        description="Recorded prompt; source FP32 layer boundaries; independent group inputs rounded to FP16",
        language_hidden_scale=residual_scale,
        stages=rows,
    ), indent=2) + "\n")


def reference_phase(args):
    from accelerate import init_empty_weights
    from transformers import Qwen2Config, Qwen2Model
    from transformers.cache_utils import DynamicCache
    import transformers

    if transformers.__version__ != "4.46.3":
        raise ValueError("Use the pinned upstream reference environment (Transformers 4.46.3)")
    install_source_path(args.source)
    record = json.loads((args.generation / "reference.json").read_text())
    if record["revision"] != REVISION or record["source_revision"] != SOURCE_REVISION:
        raise ValueError("The recorded prompt uses a different checkpoint or source")
    prompt = load_file(str(args.generation / "prompt.safetensors"))
    inputs = prompt["input_embeddings"].float()
    count = inputs.shape[1]
    if not 1 <= count <= 512 or inputs.shape != (1, count, 896):
        raise ValueError("Expected one bounded 896-channel prompt")
    config = json.loads((args.checkpoint / "config.json").read_text())
    qwen_config = Qwen2Config.from_dict(dict(config["llm_config"], vocab_size=1))
    qwen_config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen2Model(qwen_config)
    model.embed_tokens = None
    prefix = "model.model."
    state = read_weights(args.checkpoint, [prefix + "layers.", prefix + "norm."])
    model.load_state_dict({key[len(prefix):]: value for key, value in state.items()}, assign=True)
    del state
    model = model.float().eval().to(args.device)
    hidden, statistics = [inputs.cpu()], []
    handles = []
    for index, layer in enumerate(model.layers):
        def capture_layer(module, arguments, result, index=index):
            if len(hidden) != index + 1:
                raise AssertionError("Unexpected source layer execution order")
            hidden.append(result[0].detach().cpu())
        handles.append(layer.register_forward_hook(capture_layer))
        for name in ("input_layernorm", "post_attention_layernorm"):
            def capture_norm(module, arguments, index=index, name=name):
                statistics.append(dict(layer=index, name=name, **normalization_statistics(arguments[0])))
            handles.append(getattr(layer, name).register_forward_pre_hook(capture_norm))
    result = model(inputs_embeds=inputs.to(args.device), use_cache=True, past_key_values=DynamicCache())
    final_hidden = result.last_hidden_state.cpu()
    keys = torch.cat([
        key.transpose(2, 3).reshape(1, 128, 1, count).cpu()
        for key in result.past_key_values.key_cache
    ], dim=1)
    values = torch.cat([
        value.transpose(2, 3).reshape(1, 128, 1, count).cpu()
        for value in result.past_key_values.value_cache
    ], dim=1)
    for handle in handles:
        handle.remove()
    del model, result
    release(args.device)
    expected = load_file(str(args.generation / "step-0.safetensors"))["condition"]
    captured_error = relative_rms(final_hidden[:, -1:], expected)
    if captured_error > 1e-4:
        raise AssertionError(f"Original model no longer matches recorded condition: {captured_error}")
    tensors = {
        f"hidden_{index}": tensor_file(args.output, f"source-hidden-{index}", value)
        for index, value in enumerate(hidden)
    }
    tensors.update(
        final_hidden=tensor_file(args.output, "source-final-hidden", final_hidden),
        keys=tensor_file(args.output, "source-keys", keys),
        values=tensor_file(args.output, "source-values", values),
    )
    report = dict(
        repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
        torch_version=torch.__version__, transformers_version=transformers.__version__,
        device=args.device, prompt_ids=prompt["input_ids"].flatten().tolist(),
        text=record["text"], captured_condition_relative_rms=captured_error,
        normalization_statistics=statistics, tensors=tensors,
    )
    (args.output / "prompt-reference.json").write_text(json.dumps(report, indent=2) + "\n")
    stop_state = read_weights(args.checkpoint, ["stop_head."])
    graph_fixtures(args.fixture_output or args.output, hidden, final_hidden, keys, values, stop_state, args.residual_scale)
    print(json.dumps(dict(event="prompt_reference", positions=count, captured_condition_relative_rms=captured_error)), flush=True)


def simulation_phase(args):
    report = json.loads((args.output / "prompt-reference.json").read_text())
    if report["revision"] != REVISION or report["source_revision"] != SOURCE_REVISION:
        raise ValueError("Prompt fixture provenance differs from the configured source")
    specs = report["tensors"]
    source_hidden = [read_tensor(args.output, specs[f"hidden_{index}"]) for index in range(25)]
    expected_final = read_tensor(args.output, specs["final_hidden"])
    count = source_hidden[0].shape[1]
    variants = [
        ("fp32-scaled", torch.float32, "scaled-fp16", False),
        ("fp32-statistics", torch.float32, "fp32", False),
        ("fp32-bounded", torch.float32, "bounded-fp16", False),
        ("fp16-scaled", torch.float16, "scaled-fp16", False),
        ("fp16-statistics", torch.float16, "fp32", False),
        ("fp16-bounded", torch.float16, "bounded-fp16", False),
    ]
    if args.include_w8_simulation:
        # Importing the converter is only necessary in the exporter environment.
        from export import quantize
        variants += [
            ("w8-scaled", torch.float16, "scaled-fp16", True),
            ("w8-statistics", torch.float16, "fp32", True),
            ("w8-bounded", torch.float16, "bounded-fp16", True),
        ]
    if args.variants:
        variants = [variant for variant in variants if variant[0] in args.variants]
        if set(args.variants) != {variant[0] for variant in variants}:
            raise ValueError("W8 variants require --include-w8-simulation")
    experiment = f"{args.attention}-residual-{args.residual_scale:g}"
    if args.variants:
        experiment += "-" + "_".join(args.variants)
    running = {name: (channels_first(source_hidden[0]) * args.residual_scale).to(args.device, dtype) for name, dtype, _, _ in variants}
    results, failed = {name: [] for name, *_ in variants}, set()
    for index in range(24):
        prefix = "model.model"
        state = read_weights(args.checkpoint, [prefix + f".layers.{index}."])
        for name, dtype, normalization, is_quantized in variants:
            if name in failed:
                continue
            module = QwenGroup(
                state, prefix, index, 1, normalization=normalization,
                attention=args.attention, residual_scale=args.residual_scale,
            ).eval()
            inputs = qwen_inputs(count, 512, 1)
            if is_quantized:
                # Same per-projection W8 quantizer used by export.py.
                module = quantize(module, inputs, "w8a16")
            module = module.to(device=args.device, dtype=dtype)
            inputs = {key: value.to(device=args.device, dtype=dtype) for key, value in inputs.items()}
            inputs["hidden"] = running[name]
            actual, _, _ = module(**inputs)
            finite = bool(torch.isfinite(actual).all())
            row = dict(layer=index + 1, finite=finite)
            if finite:
                row["relative_rms"] = relative_rms(actual.cpu().float() / args.residual_scale, channels_first(source_hidden[index + 1]))
                running[name] = actual
                if index in (11, 23):
                    row["tensor"] = tensor_file(args.output, f"{experiment}-{name}-layer-{index + 1}", actual)
            else:
                failed.add(name)
            results[name].append(row)
            del module, inputs, actual
            release(args.device)
        del state
        print(json.dumps(dict(event="prompt_simulation_layer", layer=index + 1,
                              results={name: values[-1] for name, values in results.items()})), flush=True)
    norm_state = read_weights(args.checkpoint, ["model.model.norm."])
    from graphs import RMSNorm
    for name, dtype, normalization, _ in variants:
        if name in failed:
            continue
        norm = RMSNorm(norm_state["model.model.norm.weight"], epsilon=1e-6 * args.residual_scale**2, statistics_precision=normalization).to(args.device, dtype)
        actual = norm(running[name])
        finite = bool(torch.isfinite(actual).all())
        row = dict(stage="final_norm", finite=finite)
        if finite:
            row["relative_rms"] = relative_rms(actual.cpu(), channels_first(expected_final))
            row["last_position_relative_rms"] = relative_rms(actual[..., -1:].cpu(), channels_first(expected_final[:, -1:]))
            row["tensor"] = tensor_file(args.output, f"{experiment}-{name}-final", actual)
        results[name].append(row)
    (args.output / f"prompt-simulation-{experiment}.json").write_text(json.dumps(dict(
        repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
        torch_version=torch.__version__, device=args.device, attention=args.attention,
        language_hidden_scale=args.residual_scale,
        results=results,
    ), indent=2) + "\n")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "generation", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--phase", choices=("reference", "simulate", "fixtures", "all"), default="reference")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--attention", choices=("repeated-kv", "per-head"), default="repeated-kv")
    parser.add_argument("--include-w8-simulation", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("fp32-scaled", "fp32-statistics", "fp32-bounded",
                                                        "fp16-scaled", "fp16-statistics", "fp16-bounded",
                                                        "w8-scaled", "w8-statistics", "w8-bounded"))
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--fixture-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not 0 < args.residual_scale <= 1:
        parser.error("residual-scale must be in (0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.fixture_output:
        args.fixture_output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("reference", "all"):
        reference_phase(args)
    if args.phase == "fixtures":
        report = json.loads((args.output / "prompt-reference.json").read_text())
        specs = report["tensors"]
        hidden = [read_tensor(args.output, specs[f"hidden_{index}"]) for index in range(25)]
        graph_fixtures(
            args.fixture_output or args.output, hidden, read_tensor(args.output, specs["final_hidden"]),
            read_tensor(args.output, specs["keys"]), read_tensor(args.output, specs["values"]),
            read_weights(args.checkpoint, ["stop_head."]), args.residual_scale,
        )
    if args.phase in ("simulate", "all"):
        simulation_phase(args)


if __name__ == "__main__":
    main()
