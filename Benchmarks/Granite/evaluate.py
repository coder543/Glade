"""Run intact labelled clips sequentially; keep timing, transcripts, and WER.

Explicit model-backed experiment, excluded from routine tests. Load/file reading
is outside each backend's inference timer. Never split a fixture to fit a shape.
"""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess


def word_errors(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        row = [i]
        for j, hyp in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (ref != hyp)))
        previous = row
    return previous[-1]


def score(records):
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    normalize = EnglishTextNormalizer({})
    errors = words = 0
    for record in records:
        reference, hypothesis = normalize(record["reference"]).split(), normalize(record["text"]).split()
        record["normalized_reference"] = " ".join(reference)
        record["normalized_hypothesis"] = " ".join(hypothesis)
        record["word_errors"] = word_errors(reference, hypothesis)
        record["reference_words"] = len(reference)
        errors += record["word_errors"]
        words += len(reference)
    return dict(word_errors=errors, reference_words=words, wer=errors / max(1, words),
                normalization="transformers Whisper EnglishTextNormalizer, empty spelling mapping")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["coreai", "cpp"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--executable", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=int, default=1)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in manifest["entries"]:
        audio = args.manifest.parent / entry["audio"]
        output = args.output / (entry["id"] + ".json")
        if args.backend == "coreai":
            command = [str(args.executable), "--model", str(args.model), "--audio", str(audio),
                       "--runs", str(args.runs), "--output", str(output)]
        else:
            command = [str(args.executable), "--model", str(args.model), "--sample", str(audio),
                       "--iters", str(args.runs), "--warmup", "1", "--threads", "4", "--backend", "metal",
                       "--json-out", str(output)]
        with (args.output / (entry["id"] + ".log")).open("w") as log:
            subprocess.run(["/usr/bin/time", "-l"] + command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(output.read_text())
        text = result["texts"][0] if args.backend == "coreai" else result["hyp_text"]
        seconds = result["inference_seconds"] if args.backend == "coreai" else [v["wall_ms"] / 1000 for v in result["per_iter"]]
        memory = re.search(r"(\d+)\s+peak memory footprint", (args.output / (entry["id"] + ".log")).read_text())
        records.append(dict(id=entry["id"], reference=entry["text"], text=text,
                            audio_seconds=entry["seconds"], median_seconds=statistics.median(seconds),
                            process_peak_footprint_bytes=int(memory[1]) if memory else None))
        print(entry["id"], text, flush=True)
    report = dict(backend=args.backend, model=str(args.model), dataset=manifest,
                  accuracy=score(records), recordings=records,
                  total_audio_seconds=sum(r["audio_seconds"] for r in records),
                  total_median_seconds=sum(r["median_seconds"] for r in records),
                  scope="12 intact English LibriSpeech clips; a limited accuracy check, not a general ASR score")
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["accuracy"], flush=True)


if __name__ == "__main__":
    main()
