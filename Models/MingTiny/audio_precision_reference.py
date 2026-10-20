"""Isolate source BF16/FP16/FP32 audio arithmetic on the same saved inputs."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "reference", "voice-reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.source))
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from ming_tiny.task_protocol import configure_release_environment
    configure_release_environment()
    from ming_tiny.vae_modules import Encoder, Decoder
    from ming_tiny.aggregator import Aggregator
    from ming_tiny.modeling_audio_vae import DiagonalGaussianDistribution
    from ming_tiny.istft import ISTFT
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    refs = []
    for directory in (args.reference, args.voice_reference):
        report = json.loads((directory / "reference.json").read_text())
        assert digest(directory / "reference.safetensors") == report["files"]["reference.safetensors"]
        refs.append(load_file(str(directory / "reference.safetensors")))
    speech, voice = refs
    config = json.loads((args.checkpoint / "config.json").read_text())
    audio_config = config["audio_config"]
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def load_state(prefix, dtype):
        selected = {}
        for name, shard in index.items():
            if name.startswith(prefix):
                selected.setdefault(shard, []).append(name)
        state = {}
        for shard, names in selected.items():
            with safe_open(str(args.checkpoint / shard), framework="pt") as handle:
                for name in names:
                    value = handle.get_tensor(name)
                    state[name[len(prefix):]] = value.to(
                        torch.float32 if name.endswith("rotary_embed.inv_freq") else dtype)
        return state

    def difference(actual, expected):
        a, b = actual.detach().cpu().double(), expected.detach().cpu().double()
        assert a.shape == b.shape
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite audio precision control")
        error = a - b
        return dict(relative_rms=float(error.square().sum().sqrt() / b.square().sum().sqrt().clamp_min(1e-30)),
                    maximum_absolute=float(error.abs().max()), count=a.numel())

    rows, tensors, dtype_rows = [], {}, []
    with torch.inference_mode():
        for family in ("decoder", "encoder", "aggregator"):
            for label, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
                with init_empty_weights():
                    if family == "encoder":
                        c = audio_config["enc_kwargs"]
                        module = Encoder(c["backbone"], input_dim=c["input_dim"], hop_size=c["hop_size"],
                                         latent_dim=c["latent_dim"], patch_size=audio_config["patch_size"])
                    elif family == "decoder":
                        c = audio_config["dec_kwargs"]
                        module = Decoder(c["backbone"], output_dim=c["output_dim"],
                                         latent_dim=c["latent_dim"], patch_size=audio_config["patch_size"])
                    else:
                        options = dict(config["aggregator_config"])
                        options.pop("in_channels", None)
                        module = Aggregator(in_channels=64, llm_input_dim=1536, **options)
                prefix = "linear_proj_audio." if family == "aggregator" else f"audio.{family}."
                module.load_state_dict(load_state(prefix, dtype), assign=True, strict=True)
                module.eval().to("cuda")  # Keep nonpersistent Qwen RoPE buffers FP32.
                stages = {}
                handles = []
                if family == "decoder":
                    for name, child in (("projection", module.fc1), ("upsample", module.upsampling.upsampler),
                                        ("backbone", module.decoder), ("spectrum", module.head.out)):
                        def hook(parent, inputs, output, name=name):
                            value = output.last_hidden_state if name == "backbone" else output
                            stages[name] = value.detach().cpu().contiguous().clone()
                        handles.append(child.register_forward_hook(hook))
                context = torch.autocast("cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()
                with context:
                    if family == "decoder":
                        result = module.low_level_reconstruct(
                            speech["latents"].cuda(), stream_state=(None, None, None), use_cache=False)[0]
                        expected = speech["waveform"]
                        row = difference(result, expected)
                        if label == "bf16" and row["maximum_absolute"] != 0:
                            raise ValueError(f"Original BF16 codec was not reproduced: {row}")
                        tensors[f"{family}.{label}.waveform"] = result.cpu().contiguous().clone()
                        for name, value in stages.items():
                            tensors[f"{family}.{label}.{name}"] = value
                        dtype_rows.append(dict(family=family, precision=label,
                                               stages={name: str(value.dtype) for name, value in stages.items()},
                                               window=str(module.head.istft.window.dtype)))
                    elif family == "encoder":
                        parameters = module(voice["voice.encoder.input.0"].cuda())[0]
                        posterior = DiagonalGaussianDistribution(parameters.transpose(1, 2))
                        sampled = (posterior.mean + posterior.std * voice["voice.encoder.posterior_noise"].cuda()).transpose(1, 2)
                        row = difference(sampled, voice["voice.encoder.output.0"])
                        if label == "bf16" and row["maximum_absolute"] != 0:
                            raise ValueError(f"Original BF16 encoder was not reproduced: {row}")
                        rows.append(dict(family="posterior_means", precision=label,
                                         **difference(parameters[..., :64], voice["voice.encoder.parameters"][..., :64])))
                        expected_parameters = voice["voice.encoder.parameters"].cuda().transpose(1, 2)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            expected_std = DiagonalGaussianDistribution(expected_parameters).std
                        rows.append(dict(family="posterior_deviations", precision=label,
                                         **difference(posterior.std, expected_std)))
                        tensors[f"{family}.{label}.parameters"] = parameters.cpu().contiguous().clone()
                        tensors[f"{family}.{label}.sample"] = sampled.cpu().contiguous().clone()
                    else:
                        outputs = []
                        for step in range(2):
                            value = module(speech[f"step{step}.flow.latent.0"].cuda())
                            outputs.append(value.cpu().contiguous().clone())
                        result = torch.cat(outputs, dim=1)
                        expected = torch.cat([speech[f"step{step+1}.language.input.inputs_embeds"] for step in range(2)], dim=1)
                        row = difference(result, expected)
                        if label == "bf16" and row["maximum_absolute"] != 0:
                            raise ValueError(f"Original BF16 aggregator was not reproduced: {row}")
                        tensors[f"{family}.{label}.output"] = result
                rows.append(dict(family=family, precision=label, **row))
                print(json.dumps(rows[-1]), flush=True)
                for handle in handles:
                    handle.remove()
                del module, stages
                if family == "encoder":
                    del parameters, posterior, sampled, expected_parameters, expected_std
                else:
                    del result, expected
                gc.collect()
                torch.cuda.empty_cache()

        # Hold the original BF16 spectrum fixed and vary only host arithmetic.
        source_spectrum = tensors["decoder.bf16.spectrum"].cuda().transpose(1, 2)
        window = load_state("audio.decoder.head.istft.", torch.bfloat16)["window"].cuda()
        for label, float_spectrum, fresh_window in (
            ("original_bf16_host", False, False),
            ("float32_host_checkpoint_window", True, False),
            ("float32_host_fresh_window", True, True)):
            synthesis = ISTFT(3528, 882, 3528, padding="same").cuda()
            synthesis.window = (synthesis.window if fresh_window else window.float() if float_spectrum else window)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                spectrum = source_spectrum.float() if float_spectrum else source_spectrum
                log_magnitude, phase = spectrum.chunk(2, dim=1)
                magnitude = torch.exp(log_magnitude).clamp(max=100)
                cosine, sine = torch.cos(phase), torch.sin(phase)
                complex_spectrum = magnitude * (cosine + 1j * sine)
                waveform = synthesis(complex_spectrum)[0].unsqueeze(1)
                dtype_rows.append(dict(family="host", precision=label,
                                       log_magnitude=str(log_magnitude.dtype), magnitude=str(magnitude.dtype),
                                       phase=str(phase.dtype), cosine=str(cosine.dtype), sine=str(sine.dtype),
                                       complex_spectrum=str(complex_spectrum.dtype), window=str(synthesis.window.dtype),
                                       window_squared=str(synthesis.window.square().dtype)))
            comparison = difference(waveform, speech["waveform"])
            if label == "original_bf16_host" and comparison["maximum_absolute"] != 0:
                raise ValueError(f"Original BF16 host was not reproduced: {comparison}")
            rows.append(dict(family="host_reconstruction", precision=label, **comparison))
            tensors[f"host.{label}.waveform"] = waveform.cpu().contiguous().clone()
            print(json.dumps(rows[-1]), flush=True)
    save_file(tensors, args.output / "reference.safetensors")
    report = dict(purpose="Source arithmetic precision controls on fixed inputs; no quantization or performance measurement.",
                  source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
                  original_reference_sha256=digest(args.reference / "reference.json"),
                  original_voice_reference_sha256=digest(args.voice_reference / "reference.json"),
                  torch=torch.__version__, rows=rows, dtypes=dtype_rows,
                  files={"reference.safetensors": digest(args.output / "reference.safetensors")},
                  tensors={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in tensors.items()})
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
