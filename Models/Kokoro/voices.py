#!/usr/bin/env python3
"""Export the complete original voice inventory without re-exporting neural graphs."""
import argparse
import json
from pathlib import Path
import torch

LANGUAGES = dict(a="en-US", b="en-GB", e="es", f="fr-FR", h="hi", i="it", p="pt-BR", j="ja", z="zh")


def export(source, destination):
    files = sorted(Path(source).glob("*.pt"))
    if len(files) != 54 or {p.stem[0] for p in files} != set(LANGUAGES):
        raise ValueError("Supply the complete 54-voice Kokoro v1.0 inventory")
    destination = Path(destination)
    voices, languages = [], {}
    for file in files:
        pack = torch.load(file, weights_only=True, map_location="cpu")
        if tuple(pack.shape) != (510, 1, 256) or not torch.isfinite(pack).all():
            raise ValueError(f"Invalid original voice table: {file.name}")
        pack.float().numpy().astype("<f4").tofile(destination / (file.stem + ".f32"))
        voices.append(file.stem)
        languages[file.stem] = LANGUAGES[file.stem[0]]
    return voices, languages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.model / "metadata.json").read_text())
    metadata["voices"], metadata["voice_languages"] = export(args.voices, args.model)
    (args.model / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
