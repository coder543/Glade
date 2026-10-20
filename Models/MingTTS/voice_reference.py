"""Capture the original Ming acoustic-reference encoder on a real waveform.

Retains the exact prepared PCM, posterior mean/scale, random draw and sampled
latents so a native implementation can be compared independently of its RNG.
This is a numerical fixture generator, not a throughput benchmark.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from accelerate import init_empty_weights

from reference import REPOSITORY, REVISION, SOURCE_REVISION, install_source_path, read_weights


def write_tensor(directory, name, tensor):
    tensor = tensor.detach().cpu().float().contiguous()
    path = name + ".f32"
    tensor.numpy().astype("<f4").tofile(directory / path)
    return dict(path=path, shape=list(tensor.shape))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "audio", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    if not args.transcript.strip():
        parser.error("A matching reference transcript is required")
    torch.set_num_threads(2)
    install_source_path(args.source)
    from configuration_bailingmm import BailingMMConfig
    from audio_tokenizer.vae_modules import Encoder
    from diffusers.models.autoencoders import autoencoder_oobleck

    config = BailingMMConfig.from_pretrained(args.checkpoint).audio_tokenizer_config
    assert config.sample_rate == 44100 and config.patch_size == 4
    waveform, source_rate = torchaudio.load(args.audio, backend="soundfile")
    if waveform.numel() == 0 or not bool(torch.isfinite(waveform).all()):
        raise ValueError("Reference audio is empty or nonfinite")
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != config.sample_rate:
        waveform = torchaudio.transforms.Resample(source_rate, config.sample_rate)(waveform)
    align = config.enc_kwargs["hop_size"] * config.patch_size
    padding = (-waveform.shape[-1]) % align
    waveform = torch.nn.functional.pad(waveform, (padding, 0))
    if waveform.shape[-1] > 256 * align:
        raise ValueError("Reference exceeds the native acoustic prompt budget")
    # The source encode_prompt_latent explicitly rounds its waveform to BF16.
    # Retain those exact values, while evaluating the encoder in FP32.
    waveform = waveform.bfloat16().float()
    args.output.mkdir(parents=True, exist_ok=True)
    prepared_path = args.output / "prepared-reference.wav"
    sf.write(prepared_path, waveform.flatten().numpy(), config.sample_rate, subtype="FLOAT")

    with init_empty_weights():
        encoder = Encoder(
            encoder_args=config.enc_kwargs["backbone"],
            input_dim=config.enc_kwargs["input_dim"],
            hop_size=config.enc_kwargs["hop_size"],
            latent_dim=config.enc_kwargs["latent_dim"],
            patch_size=config.patch_size,
        )
    prefix = "audio.encoder."
    state = read_weights(args.checkpoint, [prefix])
    encoder.load_state_dict({name[len(prefix):]: value for name, value in state.items()}, assign=True)
    del state
    encoder = encoder.float().eval().to(args.device)
    parameters, _ = encoder(waveform.to(args.device))
    parameters = parameters.cpu()
    del encoder
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    elif args.device == "cuda":
        torch.cuda.empty_cache()
    posterior = autoencoder_oobleck.OobleckDiagonalGaussianDistribution(parameters.transpose(1, 2))
    draws = []
    original_random = autoencoder_oobleck.randn_tensor

    def capture_random(*arguments, **keywords):
        result = original_random(*arguments, **keywords)
        draws.append(result.detach().clone())
        return result

    autoencoder_oobleck.randn_tensor = capture_random
    try:
        latent = posterior.sample(generator=torch.Generator().manual_seed(args.seed)).transpose(1, 2)
    finally:
        autoencoder_oobleck.randn_tensor = original_random
    if len(draws) != 1:
        raise AssertionError("Unexpected upstream posterior sampling convention")
    tensors = {
        name: write_tensor(args.output, name, value)
        for name, value in dict(
            pcm=waveform,
            posterior_parameters=parameters,
            mean=posterior.mean.transpose(1, 2),
            scale=posterior.scale.transpose(1, 2),
            standard_deviation=posterior.std.transpose(1, 2),
            noise=draws[0].transpose(1, 2),
            latents=latent,
        ).items()
    }
    report = dict(
        repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
        audio=str(args.audio), audio_sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        transcript=args.transcript, source_sample_rate=source_rate,
        sample_rate=config.sample_rate, front_padding_samples=padding,
        source_input_rounding="bfloat16", reference_arithmetic="float32",
        prepared_audio=prepared_path.name,
        prepared_audio_sha256=hashlib.sha256(prepared_path.read_bytes()).hexdigest(),
        seed=args.seed, torch_version=torch.__version__, device=args.device,
        package_versions={
            name: version(name)
            for name in ("torch", "torchaudio", "transformers", "diffusers", "numpy", "soundfile")
        },
        posterior_noise_device="cpu",
        frames=latent.shape[1], tensors=tensors,
    )
    (args.output / "voice-reference.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(frames=latent.shape[1], samples=waveform.numel(), front_padding_samples=padding)))


if __name__ == "__main__":
    main()
