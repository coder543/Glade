"""Add Tiny's tokenizer, speaker network, runtime metadata and notices to its assets."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess


def copy(source, destination):
    subprocess.run(["rsync", "-a", str(source), str(destination)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "speaker", "bundle", "classification"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if (args.bundle / "metadata.json").exists():
        raise ValueError("Do not rewrite an assembled candidate")
    for path in ("language/language.json", "language/mapped-weights.json", "language/weights.bin",
                 "audio/metadata.json", "audio/resources.json", "audio/resources.f32"):
        if not (args.bundle / path).is_file():
            raise ValueError(f"Missing converted component: {path}")
    speaker = args.bundle / "speaker"
    speaker.mkdir(exist_ok=True)
    for name in ("speaker-network.json", "speaker-weights.safetensors"):
        copy(args.speaker / name, speaker / name)
    copy(Path(__file__).with_name("speaker-metadata.draft.json"), speaker / "metadata.json")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "config.json"):
        source = args.checkpoint / name
        if source.is_file():
            copy(source, args.bundle / ("upstream-config.json" if name == "config.json" else name))
    copy(args.source / "LICENSE", args.bundle / "LICENSE")
    components = [
        ("inclusionAI/Ming-3.0-tts", "MingTTS-LICENSE.txt"),
        ("FLA", "FLA-LICENSE.txt"),
        ("3D-Speaker CAMP+", "CAMPPlus-LICENSE.txt"),
        ("TorchAudio", "TorchAudio-LICENSE.txt"),
        ("Kaldi", "Kaldi-LICENSE.txt"),
    ]
    (args.bundle / "CODE-LICENSE").write_text("\n\n".join(
        title + "\n\n" + (root / "Notices" / name).read_text() for title, name in components) + "\n")
    (args.bundle / "NOTICE").write_text(
        "Ming 3.0 TTS Tiny\n\n"
        "Native model and prompt implementations adapt inclusionAI/Ming-3.0-tts, "
        "copyright (c) 2025 inclusionAI, under MIT.\n"
        "Kimi Delta Attention follows FLA 0.4.2 equations and numerical conventions, "
        "copyright (c) 2023-2025 Songlin Yang, with source credits to Yu Zhang and "
        "the Moonshot AI Team, under MIT. No upstream Triton/CUDA kernels are included.\n"
        "The CAMP+ architecture is from 3D-Speaker, copyright 3D-Speaker, under "
        "Apache License 2.0; weights come from the Ming Tiny checkpoint.\n"
        "Reference resampling follows TorchAudio's Hann-sinc implementation, "
        "copyright (c) 2017 Facebook Inc. (Soumith Chintala), under BSD 2-Clause. "
        "Log-mel features use Kaldi under Apache License 2.0.\n"
        "Complete corresponding license texts are retained in CODE-LICENSE.\n"
    )
    metadata = json.loads(Path(__file__).with_name("metadata.draft.json").read_text())
    voice_catalog = args.source / "cookbooks" / "instruction_en.md"
    voice_parser = runpy.run_path(str(root / "Models" / "MingTTS" / "voices.py"))
    metadata["builtin_voices"] = voice_parser["builtin_voices"](args.source)
    metadata["builtin_voice_catalog"] = dict(
        source_revision=metadata["source_revision"],
        source_path="cookbooks/instruction_en.md",
        sha256=hashlib.sha256(voice_catalog.read_bytes()).hexdigest(),
    )
    counts = json.loads(args.classification.read_text())["tiny"]
    metadata["parameter_counts"] = dict(
        backbone=counts["components"]["model"],
        auxiliary=counts["total"] - counts["components"]["model"],
        total=counts["total"], components=counts["components"],
        excluded_buffers=counts["registered_checkpoint_buffers"], source=counts["method"])
    (args.bundle / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.bundle / "assembly.json").write_text(json.dumps(dict(
        schema_version=1,
        metadata_sha256=hashlib.sha256((args.bundle / "metadata.json").read_bytes()).hexdigest(),
        classification_sha256=hashlib.sha256(args.classification.read_bytes()).hexdigest(),
        speaker_source=str(args.speaker),
        builtin_voice_catalog_sha256=metadata["builtin_voice_catalog"]["sha256"],
        qualification="Assembled candidate; see component references and subsequent native qualification.",
    ), indent=2) + "\n")
    print(str(args.bundle))


if __name__ == "__main__":
    main()
