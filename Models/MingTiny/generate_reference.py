"""Capture original Tiny speech, language-state and complete flow-sampler fixtures."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--text", default="Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.")
    parser.add_argument("--voice", default="US_James")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--reference-transcript")
    parser.add_argument("--target-language", default="English")
    parser.add_argument("--soundfile-loader", action="store_true",
                        help="Use the explicit SoundFile loader required by upstream when TorchAudio 2.9 removed that backend.")
    parser.add_argument("--capture-steps", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    import torch
    import soundfile as sf
    from safetensors.torch import save_file
    from ming_tiny.api import MingTinyTTS
    if bool(args.reference_audio) != bool(args.reference_transcript):
        parser.error("Reference audio and transcript must be supplied together")
    if args.soundfile_loader:
        import torchaudio
        def soundfile_load(path, *, backend):
            if backend != "soundfile":
                raise ValueError("Only the upstream explicit SoundFile path is supported")
            data, rate = sf.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), rate
        torchaudio.load = soundfile_load

    api = MingTinyTTS.from_pretrained(
        str(args.checkpoint), device="cuda:0", dtype="bf16",
        moe_backend="loop", runtime_state_dtype="stable_fp32")
    model = api.engine.model
    from ming_tiny import modeling_bailing_moe_v3 as language_source
    captured = {}
    records = []
    state = dict(step=-1, layer=-1, flow=False, flow_call=0, random_call=0, encoding=False)

    def active():
        return 0 <= state["step"] < args.capture_steps

    def tensor(name, value):
        if isinstance(value, torch.Tensor):
            # Clone now: the source updates cache/history tensors in place.
            captured[name] = value.detach().cpu().contiguous().clone()

    def tree(prefix, value):
        if isinstance(value, torch.Tensor):
            tensor(prefix, value)
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                tree(f"{prefix}.{index}", child)
        elif isinstance(value, dict):
            for key, child in value.items():
                tree(f"{prefix}.{key}", child)

    def prefix():
        return f"step{state['step']}.layer{state['layer']}"

    def before_language(module, positional, kwargs):
        state["step"] += 1
        if active():
            tree(f"step{state['step']}.language.input", kwargs)

    def after_language(module, positional, kwargs, result):
        if active():
            tensor(f"step{state['step']}.language.hidden", result.hidden_states[-1])
            tensor(f"step{state['step']}.condition", result.hidden_states[-1][:, -1:, :])

    model.model.register_forward_pre_hook(before_language, with_kwargs=True)
    model.model.register_forward_hook(after_language, with_kwargs=True)
    def embeddings_output(module, positional, result):
        tensor("prompt.ids", positional[0])
        tensor("prompt.raw_embeddings", result)
    model.get_input_embeddings().register_forward_hook(embeddings_output)
    def stop_output(module, positional, result):
        tensor(f"step{state['step']}.stop.input", positional[0])
        tensor(f"step{state['step']}.stop.logits", result)
        tensor(f"step{state['step']}.stop.probabilities", result.softmax(dim=-1))
    model.stop_head.register_forward_hook(stop_output)
    original_encode = model.audio.encode_latent
    def encode_voice(*positional, **kwargs):
        state["encoding"] = True
        tree("voice.encoder.input", positional)
        result = original_encode(*positional, **kwargs)
        tree("voice.encoder.output", result)
        state["encoding"] = False
        return result
    model.audio.encode_latent = encode_voice
    def encoder_parameters(module, positional, result):
        if state["encoding"]:
            tree("voice.encoder.parameters", result[0])
    model.audio.encoder.register_forward_hook(encoder_parameters)
    original_speaker = api.engine.extract_speaker_embedding
    def speaker_embedding(path):
        result = original_speaker(path)
        tensor("voice.speaker.embedding", result)
        return result
    api.engine.extract_speaker_embedding = speaker_embedding
    def speaker_projection(module, positional, result):
        if state["step"] < 0:
            tree("voice.speaker.projection_input", positional)
            tensor("voice.speaker.projection_output", result)
    model.spk_head.register_forward_hook(speaker_projection)
    for index, layer in enumerate(model.model.model.layers):
        def enter(module, positional, kwargs, index=index):
            state["layer"] = index
            if active() and index in (0, 1, 3):
                tree(prefix() + ".input", positional)
        def leave(module, positional, kwargs, result, index=index):
            if active():
                tree(f"step{state['step']}.layer{index}.output", result[0])
        layer.register_forward_pre_hook(enter, with_kwargs=True)
        layer.register_forward_hook(leave, with_kwargs=True)
        if index in (0, 1, 3):
            for name in ("input_layernorm", "post_attention_layernorm", "attention", "mlp"):
                child = getattr(layer, name)
                def child_output(module, positional, kwargs, result, name=name):
                    if active():
                        tree(prefix() + "." + name, result)
                child.register_forward_hook(child_output, with_kwargs=True)
            if hasattr(layer.mlp, "gate"):
                def router_output(module, positional, result):
                    if active():
                        for name, value in zip(("ids", "weights", "logits"), result):
                            tensor(prefix() + ".router." + name, value)
                layer.mlp.gate.register_forward_hook(router_output)
            if index in (0, 1):
                for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                    child = getattr(layer.attention, name)
                    def conv_before(module, positional, kwargs, name=name):
                        if active():
                            tree(prefix() + "." + name + ".input", kwargs)
                    def conv_after(module, positional, kwargs, result, name=name):
                        if active():
                            tree(prefix() + "." + name + ".output", result)
                    child.register_forward_pre_hook(conv_before, with_kwargs=True)
                    child.register_forward_hook(conv_after, with_kwargs=True)

    original_kda = language_source.chunk_kda
    def capture_kda(*positional, **kwargs):
        selected = active() and state["layer"] in (0, 1)
        if selected:
            tree(prefix() + ".kda.input", kwargs)
            records.append(dict(kind="kda", step=state["step"], layer=state["layer"],
                                options={k: v for k, v in kwargs.items()
                                         if isinstance(v, (bool, int, float, str)) or v is None}))
        result = original_kda(*positional, **kwargs)
        if selected:
            tree(prefix() + ".kda.output", result)
        return result
    language_source.chunk_kda = capture_kda

    original_sdpa = language_source.sdpa_attention_forward
    def capture_sdpa(*positional, **kwargs):
        selected = active() and state["layer"] == 3
        if selected:
            tree(prefix() + ".mla.input", positional)
            tree(prefix() + ".mla.options", kwargs)
        result = original_sdpa(*positional, **kwargs)
        if selected:
            tree(prefix() + ".mla.output", result)
        return result
    language_source.sdpa_attention_forward = capture_sdpa

    original_sample = model.flowloss.sample
    def sample(condition, history, **kwargs):
        state.update(flow=True, flow_call=0, random_call=0)
        if active():
            tensor(f"step{state['step']}.flow.condition", condition)
            tensor(f"step{state['step']}.flow.history", history)
            records.append(dict(kind="flow", step=state["step"],
                                options={k: str(v) if isinstance(v, torch.dtype) else v
                                         for k, v in kwargs.items() if k != "generator"}))
        result = original_sample(condition, history, **kwargs)
        if active():
            tree(f"step{state['step']}.flow.latent", result)
        state["flow"] = False
        return result
    model.flowloss.sample = sample
    original_forward = model.flowloss.cfm.model.forward
    def flow_forward(*positional, **kwargs):
        call = state["flow_call"]
        state["flow_call"] += 1
        label = f"step{state['step']}.flow.call{call}"
        if active():
            tree(label + ".input", positional)
            tree(label + ".kwargs", kwargs)
        result = original_forward(*positional, **kwargs)
        if active():
            tensor(label + ".output", result)
        return result
    model.flowloss.cfm.model.forward = flow_forward
    original_randn = torch.randn
    def randn(*positional, **kwargs):
        result = original_randn(*positional, **kwargs)
        if state["flow"]:
            index = state["random_call"]
            state["random_call"] += 1
            if active() or index == 0:
                tensor(f"step{state['step']}.flow.noise{index}", result)
                records.append(dict(kind="random", step=state["step"], index=index,
                                    device=str(result.device), dtype=str(result.dtype),
                                    shape=list(result.shape)))
        elif state["encoding"]:
            tensor("voice.encoder.posterior_noise", result)
        return result
    torch.randn = randn
    try:
        with torch.inference_mode():
            request = (dict(task="seed" if args.target_language in ("Chinese", "English") else "multilingual",
                            prompt_wav=str(args.reference_audio),
                            prompt_text=args.reference_transcript, target_language=args.target_language)
                       if args.reference_audio else dict(task="ip", ip=args.voice))
            result = api.generate(**request, text=args.text, log_every_n_steps=25)
    finally:
        torch.randn = original_randn
        language_source.chunk_kda = original_kda
        language_source.sdpa_attention_forward = original_sdpa
    tensor("latents", result.latents)
    tensor("waveform", result.waveform)
    tensor("stop_probabilities", torch.tensor(result.stop_probabilities))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        speaker = torch.linspace(-.5, .5, 192, device="cuda",
                                 dtype=torch.float32).reshape(1, 192).bfloat16()
        tensor("speaker_projection.input", speaker)
        tensor("speaker_projection.output", model.spk_head(speaker))
    tensor("speaker_projection.weight", model.spk_head.weight)
    tensor("speaker_projection.bias", model.spk_head.bias)
    tensor("stop_head.weight", model.stop_head.weight)
    tensor("stop_head.bias", model.stop_head.bias)
    save_file(captured, args.output / "reference.safetensors")
    sf.write(args.output / "reference.wav", result.waveform.detach().float().cpu().reshape(-1).numpy(),
             api.sample_rate, subtype="FLOAT")
    report = dict(
        schema_version=1, purpose="Instrumented original-model numerical qualification; not a performance benchmark.",
        repository="inclusionAI/Ming-3.0-tts-tiny",
        revision="b170071302cb0b06435ea784787b119f40a08be8",
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        source_files={str(path.relative_to(args.source)):
                      hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in sorted((args.source / "ming_tiny").glob("*.py"))},
        checkpoint_config_sha256=hashlib.sha256(
            (args.checkpoint / "config.json").read_bytes()).hexdigest(),
        task=request["task"], voice=None if args.reference_audio else args.voice,
        target_language=args.target_language if args.reference_audio else None,
        text=args.text, seed=1234,
        reference_audio_sha256=(hashlib.sha256(args.reference_audio.read_bytes()).hexdigest()
                                if args.reference_audio else None),
        reference_transcript=args.reference_transcript,
        audio_loader=("SoundFile FLOAT32 channels-first, matching upstream's explicit SoundFile backend"
                      if args.soundfile_loader else "Original TorchAudio"),
        sampler=dict(cfg_scale=2, flow_steps=10, sigma=.25, temperature=0),
        moe_backend="loop", runtime_state_dtype="stable_fp32", activation_dtype="bfloat16",
        stopped=result.stopped, prompt_token_count=result.prompt_token_count,
        prompt_latent_steps=result.prompt_latent_steps, latent_shape=list(result.latents.shape),
        waveform_shape=list(result.waveform.shape), sample_rate=api.sample_rate,
        versions={name: importlib.metadata.version(name) for name in
                  ("torch", "torchaudio", "transformers", "fla-core", "triton", "x-transformers")},
        runtime_environment={name: os.environ.get(name) for name in (
            "TRITON_PTXAS_PATH", "BAILING_KDA_FUSED_RECURRENT", "BAILING_MLA_ATTN",
            "MING_TINY_AUDIO_VAE_ATTN", "FLA_USE_CUDA_KDA_FWD", "FLA_USE_CUDA_KDA_BWD")},
        tensors={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                 for name, value in captured.items()}, calls=records,
        files={name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
               for name in ("reference.safetensors", "reference.wav")},
    )
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("stopped", "prompt_token_count", "latent_shape", "waveform_shape")}), flush=True)


if __name__ == "__main__":
    main()
