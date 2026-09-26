"""Unmodified IBM model.transcribe timing on this Mac's PyTorch MPS backend."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import resource
import time

import soundfile as sf
import torch
from tokenizers import Tokenizer
from transformers import AutoModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import REVISION


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path)
    source.add_argument("--manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.6)
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    entries = manifest["entries"] if manifest else [dict(id=args.audio.stem, audio=str(args.audio))]
    extractor_cls = get_class_from_dynamic_module(
        "feature_extraction_granite_speech_nar.GraniteSpeechNarFeatureExtractor", str(args.checkpoint))
    extractor = extractor_cls()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    start = time.perf_counter()
    model = AutoModel.from_pretrained(str(args.checkpoint), local_files_only=True, trust_remote_code=True,
                                      dtype=getattr(torch, args.dtype), attn_implementation="eager",
                                      device_map=args.device).eval()
    load = time.perf_counter() - start
    print("Loaded reference", load, flush=True)
    print("Rotary frequencies", model.language_model.model.rotary_emb.inv_freq[:8].float().cpu().tolist(), flush=True)
    records = []
    for entry in entries:
        audio = args.manifest.parent / entry["audio"] if manifest else args.audio
        pcm, rate = sf.read(audio, dtype="float32")
        if rate != 16000 or pcm.ndim != 1:
            raise ValueError("Expected mono 16 kHz audio")
        times, texts, drafts = [], [], []
        for i in range(args.runs + 1):
            if args.device == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            inputs = extractor(torch.from_numpy(pcm), device=args.device)
            inputs["input_features"] = inputs["input_features"].to(getattr(torch, args.dtype))
            result = model.transcribe(**inputs)
            ids = result.preds[0].cpu().tolist()
            text = tokenizer.decode(ids)
            draft = tokenizer.decode(result.encoder_preds[0].cpu().tolist())
            if args.device == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            print("Reference run", entry["id"], i, elapsed, text, "draft:", draft, flush=True)
            if i:
                times.append(elapsed)
                texts.append(text)
                drafts.append(draft)
            del inputs, result
        records.append(dict(id=entry["id"], audio=str(audio), audio_seconds=len(pcm) / rate,
                            inference_seconds=times, texts=texts, drafts=drafts,
                            reference=entry.get("text"), text=texts[0]))
    report = dict(runtime="IBM model.transcribe / transformers", revision=REVISION,
                  device=args.device, dtype=args.dtype, attention="eager (single utterance)",
                  torch_version=torch.__version__, transformers_version=version("transformers"), load_seconds=load,
                  peak_resident_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if manifest:
        from evaluate import score
        report.update(recordings=records, accuracy=score(records), dataset=manifest)
    else:
        report.update(records[0])
    if args.device == "mps":
        report["mps_driver_allocated_bytes_after_runs"] = torch.mps.driver_allocated_memory()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
