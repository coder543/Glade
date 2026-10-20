"""Write full-asset FP32 expectations plus upstream flow/ISTFT fixtures."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from graphs import AudioAggregator, FlowVelocity, QwenGroup, flow_schedule, qwen_inputs, time_features
from reference import install_source_path, read_weights, SOURCE_REVISION


def fixture_row(directory, asset, function, inputs, outputs):
    row = dict(asset=asset, function=function, inputs={}, outputs={})
    for key, value in inputs.items():
        path = f"{asset}-{function}-{key}.f16"
        value.detach().half().contiguous().numpy().tofile(directory / path)
        row["inputs"][key] = dict(path=path, shape=list(value.shape))
    for key, value in outputs.items():
        path = f"{asset}-{function}-{key}-expected.f32"
        value.detach().float().contiguous().numpy().tofile(directory / path)
        row["outputs"][key] = dict(path=path, shape=list(value.shape))
    return row


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    install_source_path(args.source)
    metadata = json.loads((args.bundle / "metadata.json").read_text())
    reduction = metadata["projection_reduction_channels"] or 0
    normalization = metadata["normalization"]
    attention = metadata["attention"]
    directory = args.bundle / "fixture"
    directory.mkdir(exist_ok=True)
    rows = []
    for asset in metadata["assets"]:
        name = asset["name"]
        family = asset.get("family")
        if name == "aggregator":
            state = read_weights(args.checkpoint, ["linear_proj_audio."])
            module = AudioAggregator(state, reduction, normalization).eval()
            cases = [("main", dict(latent=torch.randn(1, 64, 1, 1) * 0.2), ["hidden"])]
        elif name == "flow":
            state = read_weights(args.checkpoint, ["flowloss.cfm.model."])
            module = FlowVelocity(state, metadata["flow_projection_reduction_channels"] or 0, normalization).eval()
            cases = [("main", dict(noise=torch.randn(1, 64, 1, 1),
                                  condition=torch.randn(1, 896, 1, 1) * 0.5,
                                  history=torch.randn(1, 64, 1, 1) * 0.2,
                                  time_features=time_features(state, flow_schedule()[4:5])[:, :, None, None]),
                      ["velocity"])]
        else:
            prefix = {"language": "model.model", "codec": "audio.decoder.decoder",
                      "encoder": "audio.encoder.encoder", "encoder-aggregator": "audio.encoder.aggregator"}[family]
            total = 4 if family == "encoder-aggregator" else 24
            start, count = asset["layer_start"], asset["layers"]
            last = start + count == total
            output_projection = {"language": "stop_head", "codec": "audio.decoder.head.out"}.get(family) if last else None
            prefixes = [prefix + f".layers.{i}." for i in range(start, start + count)]
            if last:
                prefixes.append(prefix + ".norm.")
                if output_projection:
                    prefixes.append(output_projection + ".")
            state = read_weights(args.checkpoint, prefixes)
            module = QwenGroup(
                state, prefix, start, count, final_norm=last, output_projection=output_projection,
                reduction_channels=reduction,
                normalization=metadata["language_normalization"] if family == "language" else normalization,
                attention=metadata["language_attention"] if family == "language" else attention,
                residual_scale=metadata["language_hidden_scale"] if family == "language" else 1.0,
            ).eval()
            cases = []
            for function in asset["functions"]:
                positions = function["inputs"]["hidden"][-1]
                inputs = qwen_inputs(positions, asset["cache_capacity"], count, offset=28, past=28, window=asset["window"])
                inputs["hidden"] = torch.randn_like(inputs["hidden"]) * 0.2
                if family == "language":
                    inputs["hidden"] *= metadata["language_hidden_scale"]
                inputs["keys"] = torch.randn_like(inputs["keys"]) * 0.05
                inputs["values"] = torch.randn_like(inputs["values"]) * 0.05
                cases.append((function["name"], inputs, function["outputs"]))
        for entry, inputs, outputs in cases:
            # Swift receives FP16 tensors, so the reference starts at that same
            # representable input, then performs FP32 arithmetic with source weights.
            inputs = {key: value.half().float() for key, value in inputs.items()}
            result = module(**inputs)
            if not isinstance(result, tuple):
                result = (result,)
            rows.append(fixture_row(directory, name, entry, inputs, dict(zip(outputs, result))))
            print(json.dumps(dict(event="fixture", asset=name, function=entry)), flush=True)
        del state, module, cases, inputs, result
        gc.collect()

    from fm.CFM import CFM
    from fm.dit import DiT
    from audio_tokenizer.istft import ISTFT

    config = json.loads((args.checkpoint / "config.json").read_text())
    state = read_weights(args.checkpoint, ["flowloss.cfm.model."])
    original = DiT(in_channels=64, llm_cond_dim=896, **config["ditar_config"]).eval()
    original.load_state_dict({key[len("flowloss.cfm.model."):]: value for key, value in state.items()})
    sampler = CFM(original)
    noise = torch.randn(1, 1, 64)
    condition = torch.randn(1, 1, 896) * 0.5
    history = torch.randn(1, 1, 64) * 0.2
    sde_noise = torch.randn(10, 1, 1, 64)
    expected = sampler.sample(noise, condition, history, sde_noise, cfg_scale=2.0, sigma=0.25, temperature=0.0)
    sampler_inputs = dict(noise=noise, condition=condition, history=history, sde_noise=sde_noise)
    # This fixture retains FP32 random inputs to qualify orchestration separately
    # from device graph precision and random-number-generator implementation.
    sampler_spec = {}
    for name, value in {**sampler_inputs, "expected": expected}.items():
        path = f"sampler-{name}.f32"
        value.numpy().tofile(directory / path)
        sampler_spec[name] = dict(path=path, shape=list(value.shape))
    del state, sampler, original
    gc.collect()
    fft = ISTFT(3528, 882, 3528, padding="same")
    log_magnitude = torch.randn(1, 1765, 17) * 0.2 - 1.0
    phase = torch.randn(1, 1765, 17) * 2
    spectrum = torch.cat((log_magnitude, phase), dim=1)
    complex_spectrum = log_magnitude.exp().clamp(max=100) * torch.complex(phase.cos(), phase.sin())
    waveform, _, _ = fft(complex_spectrum)
    fft_spec = {}
    for name, value in dict(spectrum=spectrum, waveform=waveform).items():
        path = f"fft-{name}.f32"
        value.numpy().tofile(directory / path)
        fft_spec[name] = dict(path=path, shape=list(value.shape))
    (args.bundle / "reference.json").write_text(json.dumps(dict(
        source_revision=SOURCE_REVISION, stages=rows, sampler=sampler_spec, fft=fft_spec
    ), indent=2) + "\n")
    print(json.dumps(dict(assets=len(rows), waveform_samples=waveform.numel())))


if __name__ == "__main__":
    main()
