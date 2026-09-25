"""Explicit, model-backed CPU reference; never part of routine unit tests."""
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from tokenizers import Tokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from common import REVISION, collapse, edit_slots, load_source, save_json


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    pcm, sr = sf.read(args.audio, dtype="float32")
    if sr != 16000 or pcm.ndim != 1:
        raise ValueError("Reference fixture must be mono 16 kHz")
    if args.seconds:
        pcm = pcm[:int(args.seconds * sr)]
    extractor_cls = get_class_from_dynamic_module(
        "feature_extraction_granite_speech_nar.GraniteSpeechNarFeatureExtractor", str(args.checkpoint)
    )
    features = extractor_cls()(torch.from_numpy(pcm))["input_features"]
    np.save(args.output / "features.npy", features.numpy())
    start = time.perf_counter()
    encoder, config = load_source(args.checkpoint, "encoder")
    print("Loaded encoder", flush=True)
    captured_pool = []
    hook = encoder.out_bpe.register_forward_pre_hook(lambda _module, inputs: captured_pool.append(inputs[0].detach()))
    enc = encoder(features, output_hidden_states=True)
    hook.remove()
    np.save(args.output / "encoder_pooled.npy", captured_pool[0].unsqueeze(0).numpy())
    del captured_pool
    ctc = collapse(enc.logits.argmax(-1).tolist(), config.blank_token_id)
    multi = torch.cat([enc.all_hidden_states[i] for i in config.encoder_layer_indices], dim=-1)
    np.save(args.output / "encoder_multi.npy", multi.numpy())
    np.save(args.output / "ctc_ids.npy", enc.logits.argmax(-1).numpy())
    np.save(args.output / "encoder_final.npy", enc.last_hidden_state.numpy())
    del encoder, enc
    gc.collect()
    print("Encoder complete", time.perf_counter() - start, flush=True)
    projector, _ = load_source(args.checkpoint, "projector")
    audio = projector(multi)[:, :features.shape[1] // config.projector_config.downsample_rate]
    np.save(args.output / "audio_embeddings.npy", audio.numpy())
    del projector, multi
    gc.collect()
    editor, _ = load_source(args.checkpoint, "language_model.model")
    print("Loaded editor", flush=True)
    slots = edit_slots(ctc, config.blank_token_id, config.min_edit_sequence_length)
    text = editor.embed_tokens(torch.from_numpy(slots.astype(np.int64)).unsqueeze(0))
    # The source divides the acoustic embeddings by the embedding multiplier,
    # then multiplies the combined sequence by it inside the text model.
    hidden = torch.cat([audio, text * config.text_config.embedding_multiplier], dim=1)
    np.save(args.output / "editor_input.npy", hidden.numpy())
    positions = torch.arange(hidden.shape[1]).unsqueeze(0)
    cos, sin = editor.rotary_emb(hidden, positions)
    np.save(args.output / "rope_cos.npy", cos.numpy())
    np.save(args.output / "rope_sin.npy", sin.numpy())
    for i, layer in enumerate(editor.layers):
        hidden = layer(hidden, position_embeddings=(cos, sin))
        if (i + 1) % 8 == 0:
            np.save(args.output / f"editor_{i + 1}.npy", hidden.numpy())
            print("Editor layer", i + 1, flush=True)
    hidden = editor.norm(hidden[:, audio.shape[1]:])
    np.save(args.output / "editor_normalized.npy", hidden.numpy())
    # Exact argmax, bounded allocation: no audio-position vocabulary projection.
    ids = torch.cat([
        torch.nn.functional.linear(h, editor.embed_tokens.weight).argmax(-1)
        for h in hidden.split(32, dim=1)
    ], dim=1).squeeze(0).tolist()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    result = dict(revision=REVISION, audio=str(args.audio), seconds=len(pcm) / sr,
                  frames=features.shape[1], audio_positions=audio.shape[1],
                  edit_positions=len(slots), ctc_tokens=ctc, editor_ids=ids,
                  draft=tokenizer.decode(ctc), text=tokenizer.decode(collapse(ids)),
                  reference_seconds=time.perf_counter() - start)
    save_json(args.output / "reference.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
