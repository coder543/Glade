"""Package qualified runtime assets without fixtures, transcripts or diagnostics."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readme", type=Path, required=True)
    parser.add_argument("--license", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.source / "metadata.json").read_text())
    assert metadata["format"] == "qwen3-forced-aligner-coreai-v1"
    assert "Apache License" in args.license.read_text() and "Version 2.0" in args.license.read_text()
    names = ["subsampling", "audio"] + [f"text_{i}" for i in range(len(metadata["text_stage_boundaries"]) - 1)] + ["head"]
    files = ["metadata.json", "embeddings.f16", "tokenizer.json", "mel-filter.f32", "window.f32"]
    files += [f"{name}.aimodel/{part}" for name in names for part in ["main.mlirb", "main.hash", "metadata.json"]]
    assert all((args.source / name).is_file() and (args.source / name).stat().st_size for name in files)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in files:
        destination = args.output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.source / name, destination)
    shutil.copy2(args.license, args.output / "LICENSE")
    shutil.copy2(args.readme, args.output / "README.md")
    payload = [p for p in args.output.rglob("*") if p.is_file()]
    print(sum(p.stat().st_size for p in payload), "bytes in", len(payload), "files")


if __name__ == "__main__":
    main()
