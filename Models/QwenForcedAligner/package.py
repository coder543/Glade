"""Package qualified runtime assets without fixtures, transcripts or diagnostics."""
import argparse
import hashlib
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
    entries = []
    for path in sorted(args.output.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entries.append(dict(path=str(path.relative_to(args.output)), bytes=path.stat().st_size, sha256=digest))
    (args.output / "SHA256.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(sum(entry["bytes"] for entry in entries), "bytes in", len(entries) + 1, "files")


if __name__ == "__main__":
    main()
