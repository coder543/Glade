"""Run original Tiny language math with the exact native packed expert weights."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "language", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("teacher-forced", "speech"), default="teacher-forced")
    parser.add_argument("--speech-request", type=Path,
                        help="Optional saved reference-conditioned speech request and audio hash.")
    args = parser.parse_args()
    if args.speech_request and args.mode != "speech":
        parser.error("--speech-request requires --mode speech")
    if args.output.exists():
        raise ValueError("Use a new reference output directory")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.source))
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from ming_tiny.api import MingTinyTTS

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads((args.language / "mapped-weights.json").read_text())
    conversion = json.loads((args.language / "conversion.json").read_text())
    assert manifest["schemaVersion"] == 1 and manifest["modelFamily"] == "ming_3_tts_tiny_language"
    assert manifest["alignment"] == 16384 and manifest["file"] == "weights.bin"
    weight_path = args.language / manifest["file"]
    weight_hash = sha256(weight_path)
    if weight_hash != conversion["weights_sha256"]:
        raise ValueError("Packed native weights differ from their conversion manifest")
    reference_metadata = json.loads((args.reference / "reference.json").read_text())
    source_tensors = args.reference / "reference.safetensors"
    assert sha256(source_tensors) == reference_metadata["files"][source_tensors.name]
    reference = load_file(str(source_tensors))

    def mapped(name, dtype):
        row = manifest["tensors"][name]
        assert row["dtype"] == {"<u4": "uint32", "<f4": "float32"}[dtype]
        assert row["offset"] % 16384 == 0
        assert row["bytes"] == np.prod(row["shape"]) * 4
        return np.memmap(weight_path, dtype=dtype, mode="r", offset=row["offset"], shape=tuple(row["shape"]))

    class NativeExpertLinear(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(weight, requires_grad=False)

        def forward(self, value):
            # MLX's Float32 scales/biases promote quantized matmul to Float32;
            # native projection output is then explicitly rounded to BF16.
            with torch.autocast(device_type="cuda", enabled=False):
                result = torch.nn.functional.linear(value.float(), self.weight)
            return result.bfloat16()

    api = MingTinyTTS.from_pretrained(str(args.checkpoint), device="cuda:0", dtype="bf16",
                                     moe_backend="loop", runtime_state_dtype="stable_fp32")
    language = api.engine.model.model
    layers = language.model.layers
    replacements = []
    for layer_index in range(1, 24):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.model.layers.{layer_index}.mlp.experts.{projection}"
            assert manifest["quantizedLinears"][prefix] == dict(bits=4, groupSize=64)
            packed = mapped(prefix + ".weight", "<u4")
            scales = mapped(prefix + ".scales", "<f4")
            biases = mapped(prefix + ".biases", "<f4")
            assert packed.shape[0] == 128 and scales.shape == biases.shape
            for expert_index in range(128):
                original = getattr(layers[layer_index].mlp.experts[expert_index], projection)
                assert original.bias is None and tuple(original.weight.shape) == (packed.shape[1], packed.shape[2] * 8)
                bits = np.arange(8, dtype=np.uint32) * 4
                weight = ((np.asarray(packed[expert_index])[..., None] >> bits) & 15)
                weight = weight.reshape(packed.shape[1], packed.shape[2] * 8).astype(np.float32)
                weight *= np.repeat(np.asarray(scales[expert_index]), 64, axis=-1)
                weight += np.repeat(np.asarray(biases[expert_index]), 64, axis=-1)
                replacement = NativeExpertLinear(torch.from_numpy(weight).cuda()).eval()
                setattr(layers[layer_index].mlp.experts[expert_index], projection, replacement)
                del original, replacement, weight
            replacements.append(prefix)
            del packed, scales, biases
        gc.collect()
        print(json.dumps(dict(event="replaced_layer", layer=layer_index,
                              cuda_allocated_bytes=torch.cuda.memory_allocated())), flush=True)
    assert len(replacements) == len(manifest["quantizedLinears"]) == 69

    if args.mode == "speech":
        import importlib.metadata
        import os
        import soundfile as sf
        text = "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
        request = dict(task="ip", ip="US_James", text=text, seed=1234)
        reference_audio = None
        reference_transcript = None
        if args.speech_request:
            case = json.loads(args.speech_request.read_text())
            reference_audio = args.speech_request.parent / case['reference_audio']
            if sha256(reference_audio) != case['reference_audio_sha256']:
                raise ValueError("Reference audio differs from the preserved request")
            reference_transcript = case['reference_transcript']
            text = case['text']
            request = dict(task=case['task'], text=text, seed=case['seed'],
                           target_language=case['target_language'], prompt_wav=str(reference_audio),
                           prompt_text=reference_transcript)
            # TorchAudio 2.9 removed the exact SoundFile backend that the source
            # requests. Preserve its Float32 channels-first decoding boundary.
            import torchaudio
            def soundfile_load(path, *, backend):
                if backend != 'soundfile':
                    raise ValueError("Only the original SoundFile loader is supported")
                samples, rate = sf.read(path, dtype='float32', always_2d=True)
                return torch.from_numpy(samples.T.copy()), rate
            torchaudio.load = soundfile_load
        matched = dict(task=request['task'], text=text, seed=request['seed'], voice=request.get('ip'))
        if reference_audio:
            matched.update(target_language=request['target_language'], reference_transcript=reference_transcript,
                           reference_audio_sha256=sha256(reference_audio))
        if any(reference_metadata.get(key) != value for key, value in matched.items()):
            raise ValueError("The BF16 comparison reference does not describe this exact speech request")
        captured = {}
        current_step = [-1]
        noise_state = dict(encoding=False, flow=False, index=0)
        def capture(name, value):
            if isinstance(value, torch.Tensor):
                captured[name] = value.detach().cpu().contiguous().clone()
            elif isinstance(value, (tuple, list)):
                for index, child in enumerate(value):
                    capture(name + f'.{index}', child)
            elif isinstance(value, dict):
                for key, child in value.items():
                    capture(name + '.' + key, child)
        def before_language(module, positional, kwargs):
            current_step[0] += 1
            if current_step[0] < 3:
                capture(f'step{current_step[0]}.language.input', kwargs)
        def after_language(module, positional, kwargs, result):
            if current_step[0] < 3:
                capture(f'step{current_step[0]}.condition', result.hidden_states[-1][:, -1:, :])
        language.register_forward_pre_hook(before_language, with_kwargs=True)
        language.register_forward_hook(after_language, with_kwargs=True)
        def prompt_embedding(module, positional, result):
            capture('prompt.ids', positional[0])
            capture('prompt.raw_embeddings', result)
        api.engine.model.get_input_embeddings().register_forward_hook(prompt_embedding)
        original_encode = api.engine.model.audio.encode_latent
        def encode(*positional, **kwargs):
            noise_state['encoding'] = True
            try:
                result = original_encode(*positional, **kwargs)
                capture('voice.encoder.output', result)
                return result
            finally:
                noise_state['encoding'] = False
        api.engine.model.audio.encode_latent = encode
        original_speaker = api.engine.extract_speaker_embedding
        def speaker(path):
            result = original_speaker(path)
            capture('voice.speaker.embedding', result)
            return result
        api.engine.extract_speaker_embedding = speaker
        def speaker_projection(module, positional, result):
            if current_step[0] < 0:
                capture('voice.speaker.projection_input', positional)
                capture('voice.speaker.projection_output', result)
        api.engine.model.spk_head.register_forward_hook(speaker_projection)
        original_sample = api.engine.model.flowloss.sample
        def sample(*positional, **kwargs):
            noise_state.update(flow=True, index=0)
            try:
                return original_sample(*positional, **kwargs)
            finally:
                noise_state['flow'] = False
        api.engine.model.flowloss.sample = sample
        original_randn = torch.randn
        def randn(*positional, **kwargs):
            value = original_randn(*positional, **kwargs)
            if noise_state['encoding']:
                capture('voice.encoder.posterior_noise', value)
            elif noise_state['flow']:
                if noise_state['index'] == 0:
                    capture(f'step{current_step[0]}.flow.noise0', value)
                noise_state['index'] += 1
            return value
        torch.randn = randn
        try:
            with torch.inference_mode():
                result = api.generate(**request, log_every_n_steps=25)
        finally:
            torch.randn = original_randn
        tensors = dict(captured, latents=result.latents.detach().cpu().contiguous(),
                       waveform=result.waveform.detach().cpu().contiguous(),
                       stop_probabilities=torch.tensor(result.stop_probabilities))
        if not all(torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError("Nonfinite exact-W4 speech output")
        save_file(tensors, args.output / "reference.safetensors")
        sf.write(args.output / "reference.wav", tensors["waveform"].float().reshape(-1).numpy(),
                 api.sample_rate, subtype="FLOAT")
        report = dict(
            purpose="Exact packed-W4 end-to-end source speech control; not a performance measurement.",
            repository=reference_metadata["repository"], revision=reference_metadata["revision"],
            source_revision=reference_metadata["source_revision"],
            source_files={str(path.relative_to(args.source)): sha256(path)
                          for path in sorted((args.source / "ming_tiny").glob("*.py"))},
            source_reference_sha256=sha256(args.reference / "reference.json"),
            packed_weights_sha256=weight_hash,
            packed_manifest_sha256=sha256(args.language / "mapped-weights.json"),
            policy="Only routed expert projections replaced: exact low-nibble-first W4/group64 affine dequantization in Float32, autocast disabled for expert Float32 matmul, each projection output BF16. Other original model math unchanged; TF32 disabled.",
            task=request['task'], voice=request.get('ip'), text=text, seed=request['seed'],
            target_language=request.get('target_language'), reference_transcript=reference_transcript,
            reference_audio_sha256=sha256(reference_audio) if reference_audio else None,
            request_sha256=sha256(args.speech_request) if args.speech_request else None,
            audio_loader='SoundFile Float32 channels-first shim' if reference_audio else None,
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
            files={name: sha256(args.output / name) for name in ("reference.safetensors", "reference.wav")},
            tensors={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in tensors.items()})
        (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in
                          ("stopped", "prompt_token_count", "latent_shape", "waveform_shape")}), flush=True)
        return

    captured, chunks = {}, {}
    current = dict(mode="", step=0)
    def capture_layer(index):
        def capture(module, inputs, outputs):
            key = f"{current['mode']}.step{current['step']}.layer{index}.output"
            chunks.setdefault(key, []).append(outputs[0].detach().cpu().contiguous().clone())
        return capture
    handles = [layer.register_forward_hook(capture_layer(index)) for index, layer in enumerate(layers)]

    def difference(actual, expected):
        assert actual.shape == expected.shape
        a, b = actual.double(), expected.double()
        delta = a - b
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite teacher-forced language output")
        return dict(count=a.numel(), relativeRMS=float(delta.square().sum().sqrt() / b.square().sum().sqrt().clamp_min(1e-30)),
                    maximumAbsolute=float(delta.abs().max()),
                    cosine=float((a*b).sum() / (a.square().sum()*b.square().sum()).sqrt().clamp_min(1e-30)))

    summaries = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for mode, partition in (("full", 0), ("partitioned", 16)):
            cache = None
            for step in range(3):
                current.update(mode=mode, step=step)
                source_prefix = f"step{step}.language.input."
                embedding = reference[source_prefix + "inputs_embeds"].cuda()
                positions = reference[source_prefix + "position_ids"].cuda()
                cache_positions = reference[source_prefix + "cache_position"].cuda()
                size = partition if step == 0 and partition else embedding.shape[1]
                hidden_parts = []
                for start in range(0, embedding.shape[1], size):
                    end = min(start + size, embedding.shape[1])
                    result = language(inputs_embeds=embedding[:, start:end],
                                      position_ids=positions[:, start:end],
                                      cache_position=cache_positions[start:end],
                                      past_key_values=cache, use_cache=True,
                                      output_hidden_states=True, return_dict=True)
                    cache = result.past_key_values
                    hidden_parts.append(result.hidden_states[-1].detach().cpu().contiguous().clone())
                hidden = torch.cat(hidden_parts, dim=1)
                prefix = f"{mode}.step{step}"
                captured[prefix + ".hidden"] = hidden
                captured[prefix + ".condition"] = hidden[:, -1:, :].clone()
                layer_differences = []
                for index in range(24):
                    key = prefix + f".layer{index}.output"
                    captured[key] = torch.cat(chunks.pop(key), dim=1)
                    layer_differences.append(dict(layer=index, **difference(captured[key], reference[f"step{step}.layer{index}.output"])))
                row = dict(mode=mode, step=step, layers=layer_differences,
                           hidden=difference(hidden, reference[f"step{step}.language.hidden"]),
                           condition=difference(hidden[:, -1:, :], reference[f"step{step}.condition"]))
                summaries.append(row)
                print(json.dumps({k:v for k,v in row.items() if k != "layers"}), flush=True)
            cache = None
            # Preserve the completed full-prefill control before trying partitioning.
            save_file(captured, args.output / "reference.safetensors")
    for handle in handles:
        handle.remove()
    report = dict(
        purpose="Instrumented teacher-forced numerical control; not a throughput or speech-quality benchmark.",
        repository=reference_metadata["repository"], revision=reference_metadata["revision"],
        source_revision=reference_metadata["source_revision"],
        source_reference_sha256=sha256(args.reference / "reference.json"),
        source_tensor_sha256=sha256(source_tensors), packed_weights_sha256=weight_hash,
        packed_manifest_sha256=sha256(args.language / "mapped-weights.json"),
        policy="Only routed expert projections replaced: exact low-nibble-first W4/group64 affine dequantization in Float32, autocast disabled for expert Float32 matmul, each projection output BF16. Other original model math unchanged; TF32 disabled.",
        torch=torch.__version__, replacements=replacements, comparisons_to_original=summaries,
        files={"reference.safetensors": sha256(args.output / "reference.safetensors")},
        tensors={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name,value in captured.items()})
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
