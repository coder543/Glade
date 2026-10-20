"""Run the upstream dense Ming generator and retain its continuous latents.

This is an explicit model qualification command. It omits the unused reference
encoder for unconditioned/built-in-voice requests to bound memory. No model math,
flow defaults, stop decisions or waveform reconstruction are changed.
The input is one already-prepared fragment; frontend_reference.py independently
qualifies upstream normalization and splitting before this generator is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import soundfile as sf
from accelerate import init_empty_weights
from safetensors.torch import save_file
from transformers import AutoTokenizer

from reference import REPOSITORY, REVISION, SOURCE_REVISION, install_source_path, read_weights


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default="Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.")
    parser.add_argument("--language", default="en")
    parser.add_argument("--voice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    install_source_path(args.source)
    import tts_tasks
    from configuration_bailingmm import BailingMMConfig
    from modeling_bailingmm import BailingMMNativeForConditionalGeneration
    from ming_tts import trim_trailing_silence

    config = BailingMMConfig.from_pretrained(args.checkpoint)
    with init_empty_weights():
        model = BailingMMNativeForConditionalGeneration(config)
    # References for plain and built-in voices never invoke this encoder.
    model.audio.encoder = None
    state = read_weights(args.checkpoint, ["model.", "flowloss.", "linear_proj_audio.",
                                          "audio.decoder.", "stop_head.", "spk_head."])
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) - {"model.lm_head.weight"} or unexpected:
        raise AssertionError((missing, unexpected))
    model.tie_weights()
    del state
    model = model.float().eval().to(args.device)
    model.tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompt = tts_tasks.build_tts_prompt(args.language)
    instruction = tts_tasks.build_task_instruction("IP", ip=args.voice) if args.voice else None
    input_ids, inputs_embeds = model.prepare_input_embed(prompt, args.text, instruction=instruction)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(dict(input_ids=input_ids.cpu().contiguous(), input_embeddings=inputs_embeds.cpu().contiguous()),
              str(args.output / "prompt.safetensors"))
    noises = []
    original_sample = model.flowloss.sample

    def capture(condition, history, cfg=1.0, patch_size=1, sigma=0.25, temperature=0, steps=10):
        noise = torch.randn((condition.shape[0], patch_size, 64), device=condition.device, dtype=condition.dtype)
        sde_noise = torch.randn((steps, *noise.shape), device=condition.device, dtype=condition.dtype)
        result = model.flowloss.cfm.sample(noise=noise, c=condition, latent_history=history,
                                          sde_noise=sde_noise, cfg_scale=cfg, patch_size=patch_size,
                                          sigma=sigma, temperature=temperature)
        noises.append(dict(condition=condition.detach().cpu(), history=history.detach().cpu(),
                           noise=noise.detach().cpu(), sde_noise=sde_noise.detach().cpu(),
                           latent=result.detach().cpu()))
        return result

    model.flowloss.sample = capture
    if args.device == "mps":
        torch.mps.synchronize()
    elif args.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    latents, stopped = [], False
    for latent, stopped in model.sample(prompt, args.text, instruction=instruction):
        latents.append(latent)
    if not stopped:
        raise RuntimeError("Upstream generation exhausted its context without the stop head firing")
    latents = torch.cat(latents, dim=1)
    # Apple's MPS FFT support varies by PyTorch build. Keep the waveform
    # reference on CPU while preserving the exact source decoder/ISTFT path.
    model.audio.decoder.to("cpu")
    waveform = model.audio.decode(latents.cpu(), use_cache=False, last_chunk=True)[0]
    waveform = trim_trailing_silence(waveform, 44100)
    elapsed = time.perf_counter() - start
    save_file(dict(latents=latents.cpu().contiguous(), waveform=waveform.cpu().contiguous()),
              str(args.output / "generation.safetensors"))
    latents.detach().cpu().float().contiguous().numpy().tofile(args.output / "latents.f32")
    waveform.detach().cpu().float().contiguous().numpy().tofile(args.output / "waveform.f32")
    for index, values in enumerate(noises):
        if index < 3:
            save_file({key: value.contiguous() for key, value in values.items()},
                      str(args.output / f"step-{index}.safetensors"))
    sf.write(args.output / "reference.wav", waveform.flatten().numpy(), 44100)
    record = dict(repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
                  text=args.text, language=args.language, voice=args.voice, seed=args.seed,
                  device=args.device, dtype="float32", frames=int(latents.shape[1]),
                  sample_rate=44100, audio_seconds=waveform.numel() / 44100,
                  elapsed_seconds=elapsed,
                  codec_fixture=dict(latents=dict(path="latents.f32", shape=list(latents.shape)),
                                     waveform=dict(path="waveform.f32", shape=list(waveform.shape))),
                  timing_scope="Reference correctness run with synchronous fixture copies and CPU waveform decode; not a speed benchmark")
    (args.output / "reference.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    model.flowloss.sample = original_sample


if __name__ == "__main__":
    main()
