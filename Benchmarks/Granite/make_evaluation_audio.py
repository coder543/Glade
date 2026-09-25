"""Extract intact, labelled LibriSpeech fixtures from a small pinned Parquet.

Download with hf download (see constants below). No inference or model downloads.
The resulting manifest is a small accuracy check, not a representative ASR score.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

REPOSITORY = "hf-internal-testing/librispeech_asr_dummy"
REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SHA256 = "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dataset content does not match the pinned fixture")
    args.output.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in pq.read_table(args.parquet).to_pylist():
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        seconds = len(samples) / rate
        if rate != 16000 or samples.ndim != 1:
            raise ValueError("Expected original 16 kHz mono recordings")
        if not 5 <= seconds <= 20:
            continue
        name = row["id"] + ".wav"
        sf.write(args.output / name, samples, rate, subtype="FLOAT")
        entries.append(dict(id=row["id"], audio=name, seconds=seconds, text=row["text"],
                            sha256=hashlib.sha256((args.output / name).read_bytes()).hexdigest()))
        if len(entries) == 12:
            break
    result = dict(repository=REPOSITORY, revision=REVISION, parquet_sha256=SHA256,
                  selection="first 12 intact validation recordings lasting 5 to 20 seconds",
                  purpose="English accuracy check, disjoint from JFK calibration excerpts", entries=entries)
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", len(entries), "intact recordings;", sum(r["seconds"] for r in entries), "seconds")


if __name__ == "__main__":
    main()
