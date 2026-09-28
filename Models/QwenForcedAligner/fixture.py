"""Capture an independent source run for native end-to-end and stage checks."""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from reference import load, inputs, REPOSITORY, REVISION, TRANSFORMERS_REVISION


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--language", default="English")
    p.add_argument("--probe-unlisted-language", action="store_true",
                   help="Use the source's language-neutral word splitter, bypassing only its advertised-language check")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--text-boundaries", type=int, nargs="+", default=[1, 4, 8, 12, 16, 20, 24, 28],
                   help="Text-layer outputs to capture for stage-grouping experiments; layer 28 is always included")
    a = p.parse_args()
    if not all(1 <= index <= 28 for index in a.text_boundaries):
        p.error("text boundaries must be between 1 and 28")
    text_boundaries = set(a.text_boundaries) | {28}
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    model, processor = load(a.checkpoint, dtype=getattr(torch, a.dtype), device=a.device)
    pcm, rate = sf.read(a.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1
    data, words = inputs(processor, pcm, a.text.read_text(), None if a.probe_unlisted_language else a.language)
    specs = {}

    def save(name, tensor):
        value = tensor.detach().float().contiguous().cpu()
        assert torch.isfinite(value).all(), name
        value.numpy().tofile(a.output / (name + ".f32"))
        specs[name] = dict(shape=list(value.shape), path=name + ".f32")

    save("features", data.input_features)
    handles = []
    handles.append(model.model.audio_tower.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: save("audio-input", args[0]), with_kwargs=True))
    handles.append(model.model.multi_modal_projector.register_forward_hook(
        lambda module, args, output: save("audio-output", output)))
    handles.append(model.model.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: save("text-0", kwargs["inputs_embeds"]), with_kwargs=True))
    for i, layer in enumerate(model.model.language_model.layers, 1):
        if i in text_boundaries:
            handles.append(layer.register_forward_hook(
                lambda module, args, output, i=i: save("text-" + str(i), output[0] if isinstance(output, tuple) else output)))
    data = data.to(model.device, dtype=getattr(torch, a.dtype))
    output = model(**data, use_cache=False)
    for handle in handles:
        handle.remove()
    timestamp_mask = data.input_ids[0] == model.config.timestamp_token_id
    save("timestamp-logits", output.logits[0, timestamp_mask])
    decoded = processor.decode_forced_alignment(output.logits, data.input_ids, words, model.config.timestamp_token_id)[0]
    manifest = dict(repository=REPOSITORY, revision=REVISION, transformers_revision=TRANSFORMERS_REVISION,
        language=a.language, unlisted_language_probe=a.probe_unlisted_language, dtype=a.dtype,
        sample_count=len(pcm), valid_mel_frames=int(data.input_features_mask.sum()),
        input_ids=data.input_ids[0].cpu().tolist(), words=words[0], word_timings=decoded,
        timestamp_positions=timestamp_mask.nonzero().flatten().cpu().tolist(),
        timestamp_classes=output.logits[0, timestamp_mask].argmax(-1).cpu().tolist(), tensors=specs)
    (a.output / "fixture.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("Captured", len(pcm) / rate, "seconds;", len(manifest["input_ids"]), "positions;", len(words[0]), "words", flush=True)


if __name__ == "__main__":
    main()
