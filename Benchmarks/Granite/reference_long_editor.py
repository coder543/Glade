"""Diagnose long-context quality using IBM's FP32 editor on supplied embeddings.

Query tiling bounds the reference attention allocation but every query sees
all keys in one softmax. This is a numerical/quality reference, not a stock
IBM end-to-end latency measurement. Source layers are loaded individually.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import collapse, load_editor_layers, source_types, save_json
from memory import usage


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--queries", type=int, default=128)
    args = p.parse_args()
    torch.set_num_threads(4)
    data = json.loads((args.input / "input.json").read_text())
    length = data["positions"]
    values = np.fromfile(args.input / "editor-input.f16", dtype=np.float16).reshape(2048, length).T.copy()
    hidden = torch.from_numpy(values).unsqueeze(0).to(device=args.device, dtype=torch.float32)
    del values
    mod, config = source_types(args.checkpoint)

    def bounded_attention(module, query, key, value, attention_mask, scaling, **kwargs):
        assert attention_mask is None
        key = mod.repeat_kv(key, module.num_key_value_groups)
        value = mod.repeat_kv(value, module.num_key_value_groups)
        pieces = []
        for left in range(0, query.shape[2], args.queries):
            q = query[:, :, left:left + args.queries]
            scores = torch.matmul(q, key.transpose(2, 3)) * scaling
            probabilities = scores.softmax(-1)
            pieces.append(torch.matmul(probabilities, value))
        return torch.cat(pieces, dim=2).transpose(1, 2).contiguous(), None

    mod.eager_attention_forward = bounded_attention
    rotary = mod.GraniteSpeechNarRotaryEmbedding(config.text_config).to(args.device)
    cos, sin = rotary(hidden, torch.arange(length, device=args.device).unsqueeze(0))
    records = []
    for index in range(40):
        start = time.perf_counter()
        layers, _ = load_editor_layers(args.checkpoint, index, index + 1)
        layer = layers[0].to(args.device)
        hidden = layer(hidden, position_embeddings=(cos, sin))
        if args.device == "mps":
            torch.mps.synchronize()
        record = dict(layer=index + 1, seconds=time.perf_counter() - start, **usage())
        print(record, flush=True)
        records.append(record)
        if not torch.isfinite(hidden).all().item():
            raise ValueError("Nonfinite reference layer")
        del layer, layers
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        if record["footprint_bytes"] > 7 * 1024**3 or record["local_free_bytes"] < 4 * 1024**3:
            raise RuntimeError("Reference memory guard")
    norm = mod.GraniteSpeechNarRMSNorm(2048, eps=config.text_config.rms_norm_eps)
    with safe_open(str(args.checkpoint / "model.safetensors"), framework="pt") as f:
        norm.load_state_dict(dict(weight=f.get_tensor("language_model.model.norm.weight").float()))
        embedding = f.get_tensor("language_model.model.embed_tokens.weight").to(device=args.device, dtype=torch.float32)
    hidden = norm.to(args.device)(hidden[:, data["audio_positions"]:])
    ids = []
    for chunk in hidden.split(32, dim=1):
        ids.extend(torch.nn.functional.linear(chunk, embedding).argmax(-1).cpu().flatten().tolist())
    tokens = collapse(ids)
    text = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json")).decode(tokens)
    save_json(args.output, dict(text=text, token_ids=tokens, input=str(args.input), positions=length,
        device=args.device, precision="float32", attention="query-tiled, full-key softmax", layers=records,
        note="Editor-only diagnostic on native acoustic/draft embeddings; not end-to-end reference timing"))
    print(text, flush=True)


if __name__ == "__main__":
    main()
