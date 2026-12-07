"""Compare captured encoder projections with one fixed FP32 RNNT decoder."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor, NemotronAsrStreamingForRNNT
from transformers.models.nemotron_asr_streaming.generation_nemotron_asr_streaming import NemotronAsrStreamingRNNTDecoderCache


def decode(model, frames):
    blank = model.config.blank_token_id
    cache = NemotronAsrStreamingRNNTDecoderCache(model.config)
    def predict(token):
        return model.decoder(torch.tensor([[token]]), cache)
    prediction = predict(blank)
    tokens, times = [], []
    for i, frame in enumerate(frames):
        for _ in range(model.config.max_symbols_per_step):
            token = model.joint(prediction, frame[None, None]).argmax(-1).item()
            if token == blank:
                break
            tokens.append(token)
            times.append(i)
            prediction = predict(token)
    return tokens, times


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("captures", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = NemotronAsrStreamingForRNNT.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    profiles = json.loads((args.probe / "manifest.json").read_text())
    results = {}
    for name, profile in profiles.items():
        rows = {}
        for capture in [None, *args.captures]:
            chunks = []
            for i, q in enumerate(profile["schedule"]):
                if capture is None:
                    raw = np.fromfile(args.probe / name / f"expected-{i}.f32", dtype=np.float32).reshape(640, q).T
                else:
                    raw = np.fromfile(capture / f"{name}-{i}.f32", dtype=np.float32).reshape(q, 640)
                chunks.append(raw)
            ids, emission = decode(model, torch.from_numpy(np.concatenate(chunks)))
            case = "source" if capture is None else capture.name
            rows[case] = dict(tokens=ids, frames=emission,
                              text=processor.tokenizer.decode(ids, skip_special_tokens=True))
            print(name, case, "tokens match source", ids == rows["source"]["tokens"],
                  "frames match source", emission == rows["source"]["frames"], flush=True)
        results[name] = rows
    args.output.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
