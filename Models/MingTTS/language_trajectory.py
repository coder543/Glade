"""Reconstruct a recorded Ming AR trajectory by teacher-forcing its latents.

One batched audio-aggregator call and one causal Qwen call recover the hidden
conditions and stop-head margins for every recorded step. No new flow samples
or waveforms are generated.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2Model

from reference import REPOSITORY, REVISION, SOURCE_REVISION, install_source_path, read_weights, relative_rms


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    install_source_path(args.source)
    from fm.dit import Aggregator

    record = json.loads((args.generation / "reference.json").read_text())
    if record["revision"] != REVISION or record["source_revision"] != SOURCE_REVISION:
        raise ValueError("The recorded trajectory uses a different source/checkpoint")
    config = json.loads((args.checkpoint / "config.json").read_text())
    prompt = load_file(str(args.generation / "prompt.safetensors"))
    generation = load_file(str(args.generation / "generation.safetensors"))
    latents = generation["latents"]
    if latents.ndim != 3 or latents.shape[0] != 1 or latents.shape[2] != 64:
        raise ValueError("Expected a single recorded Ming latent sequence")
    frames = latents.shape[1]
    if frames < 3:
        raise ValueError("Need at least three recorded steps")
    del generation
    args.output.mkdir(parents=True, exist_ok=True)

    with init_empty_weights():
        aggregator = Aggregator(in_channels=64, llm_input_dim=896, **config["aggregator_config"])
    prefix = "linear_proj_audio."
    state = read_weights(args.checkpoint, [prefix])
    aggregator.load_state_dict({key[len(prefix):]: value for key, value in state.items()}, assign=True)
    del state
    aggregator = aggregator.float().eval().to(args.device)
    patches = latents[:, :-1].reshape(-1, 1, 64).to(args.device)
    audio_embeddings = aggregator(patches).reshape(1, frames - 1, 896).cpu()
    del aggregator, patches
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    elif args.device == "cuda":
        torch.cuda.empty_cache()
    print("Projected recorded acoustic latents", flush=True)

    qwen_config = Qwen2Config.from_dict(dict(config["llm_config"], vocab_size=1))
    qwen_config._attn_implementation = "sdpa"
    with init_empty_weights():
        language = Qwen2Model(qwen_config)
    # Inputs are already embedded; an unused token table must not consume RAM.
    language.embed_tokens = None
    prefix = "model.model."
    state = read_weights(args.checkpoint, [prefix + "layers.", prefix + "norm."])
    language.load_state_dict({key[len(prefix):]: value for key, value in state.items()}, assign=True)
    del state
    language = language.float().eval().to(args.device)
    inputs = torch.cat((prompt["input_embeddings"], audio_embeddings), dim=1).to(args.device)
    hidden = language(inputs_embeds=inputs, use_cache=False).last_hidden_state.cpu()
    prompt_count = prompt["input_embeddings"].shape[1]
    conditions = hidden[:, prompt_count - 1:]
    if conditions.shape != (1, frames, 896):
        raise ValueError("Teacher-forced conditions do not align with recorded frames")
    del language, inputs, hidden
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    elif args.device == "cuda":
        torch.cuda.empty_cache()

    errors = []
    for index in range(3):
        expected = load_file(str(args.generation / f"step-{index}.safetensors"))["condition"]
        error = relative_rms(conditions[:, index:index + 1], expected)
        errors.append(error)
    if max(errors) > 1e-4:
        raise AssertionError(f"Teacher forcing changed the captured prefix: {errors}")
    state = read_weights(args.checkpoint, ["stop_head."])
    stop_logits = torch.nn.functional.linear(
        conditions, state["stop_head.weight"], state["stop_head.bias"])
    margins = (stop_logits[0, :, 1] - stop_logits[0, :, 0]).tolist()
    stop = next((index for index, margin in enumerate(margins) if index >= 4 and margin > 0), None)
    tensors = dict(prompt_embeddings=prompt["input_embeddings"], audio_embeddings=audio_embeddings,
                   latents=latents, conditions=conditions, stop_logits=stop_logits)
    specs = {}
    for name, tensor in tensors.items():
        path = name + ".f32"
        tensor.float().contiguous().numpy().tofile(args.output / path)
        specs[name] = dict(path=path, shape=list(tensor.shape), dtype="float32")
    result = dict(repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
                  text=record["text"], language=record["language"], voice=record["voice"],
                  device=args.device, dtype="float32", torch_version=torch.__version__,
                  prompt_ids=prompt["input_ids"].flatten().tolist(), recorded_frames=frames,
                  captured_prefix_relative_rms=errors, first_stop_index=stop, stop_margins=margins,
                  tensors=specs)
    (args.output / "language-trajectory.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(recorded_frames=frames, prefix_relative_rms=errors,
                          first_stop_index=stop, final_stop_margin=margins[-1])))


if __name__ == "__main__":
    main()
