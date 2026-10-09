#!/usr/bin/env python3
"""Attach qualified Misaki assets to a Kokoro or Paradee distribution."""
import argparse
import json
import shutil
import sys
from pathlib import Path

FILES = ["metadata.json", "tensors.json", "weights.f32", "us_gold.json.zlib", "us_silver.json.zlib",
         "MISAKI-LICENSE", "BART-LICENSE", "SPACY-LICENSE", "SPACY-SOURCES", "NOTICE"]


def attach(frontend, model, languages=("en-US",)):
    frontend, model = Path(frontend), Path(model)
    config = json.loads((frontend / "metadata.json").read_text())
    if config["format"] != "misaki-v1":
        raise ValueError("Unsupported Misaki frontend")
    languages = sorted(set(languages))
    files = list(FILES)
    if "en-GB" in languages:
        files += ["gb_gold.json.zlib", "gb_silver.json.zlib"]
    if any(lang not in ("en-US", "ja", "zh") for lang in languages):
        files += ["multilingual/config.json", "multilingual/tensors.json", "multilingual/weights.f32", "multilingual/LICENSE", "multilingual/GRUUT-LICENSE"]
    for lang in languages:
        if lang not in ("en-US", "en-GB", "ja", "zh"):
            files += [f"multilingual/{lang}.json.zlib"]
    if "ja" in languages:
        files += ["japanese/mapping.json", "japanese/dictionary.json", "japanese/sys.dic.zlib", "japanese/matrix.bin.zlib", "japanese/char.bin", "japanese/unk.dic", "japanese/dicrc", "japanese/mecabrc", "japanese/BSD", "japanese/MECAB-LICENSE", "japanese/CUTLET-LICENSE"]
    if "zh" in languages:
        files += ["chinese/lexicon.json.zlib", "chinese/NOTICE", "chinese/JIEBA-LICENSE", "chinese/PYPINYIN-LICENSE", "chinese/CN2AN-LICENSE"]
    for name in files:
        if not (frontend / name).is_file():
            raise ValueError(f"Missing frontend asset: {name}")
    destination = model / "frontend"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in files:
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frontend / name, destination / name)
    return dict(format="misaki-v1", directory="frontend", languages=languages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.model / "metadata.json").read_text())
    if metadata["model_family"] not in ("kokoro", "paradee"):
        parser.error("Choose a Kokoro or Paradee model")
    languages = metadata["voice_languages"].values() if metadata["model_family"] == "kokoro" else ["en-US"]
    metadata["frontend"] = attach(args.frontend, args.model, languages)
    (args.model / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")

    if metadata["model_family"] == "kokoro":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Distribution"))
        from languages import kokoro
        kokoro(args.model)
