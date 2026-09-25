"""Score recordings against the user's pinned stt-bench-matrix reference.

Primary normalization matches bench/wer.py at the pinned source revision.
Whisper normalization is reported separately to expose formatting effects.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from evaluate import word_errors

REVISION = "4689df1aec5dd0e96b223caf3a9a176675c10fa5"
SOURCE = f"https://github.com/coder543/stt-bench-matrix/blob/{REVISION}/samples/jfk_rice_16k.txt"


def normalize(text):
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"\[[^\]]+\]", " ", text)
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text).split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    whisper = EnglishTextNormalizer({})
    text = args.reference.read_text()
    references = {"benchmark": normalize(text).split(), "whisper": whisper(text).split()}
    records = []
    for path in args.results:
        result = json.loads(path.read_text())
        runs = result.get("runs", [result])
        texts = {run["text"] for run in runs}
        variants = []
        for hypothesis in sorted(texts):
            scores = {}
            for key, clean in [("benchmark", normalize), ("whisper", whisper)]:
                words = references[key]
                errors = word_errors(words, clean(hypothesis).split())
                scores[key] = dict(errors=errors, reference_words=len(words), wer=errors / len(words))
            variants.append(scores)
        records.append(dict(result=path.name, stable=len(texts) == 1, scores=variants))
        print(path.name, variants, flush=True)
    report = dict(reference=SOURCE, reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        normalization_source=f"https://github.com/coder543/stt-bench-matrix/blob/{REVISION}/src/stt_bench_matrix/bench/wer.py",
        note="Primary WER follows the benchmark's lowercase/tag/bracket/punctuation handling. Secondary Whisper normalization additionally reconciles numbers and other orthographic variants. Scores use the user-supplied benchmark reference, not the earlier Rice website transcript.",
        results=records)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__": main()
