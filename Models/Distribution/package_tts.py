"""Package qualified TTS graphs, preserving computation and runtime metadata."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess


def _relative_path(value):
    if (not isinstance(value, str) or not value or "\\" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError("Invalid runtime resource path: " + repr(value))
    return Path(value)


def _source_path(source: Path, name: str):
    path = source / _relative_path(name)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(source.resolve(strict=True)):
        raise ValueError("Runtime resource escapes source bundle: " + name)
    return resolved


def _tiny_contents(source: Path, metadata):
    resources = [metadata[key] for key in (
        "tokenizer", "tokenizer_config", "special_tokens_map",
        "language_configuration", "language_source_configuration",
        "speaker_configuration", "audio_configuration",
    )]
    language_path = _relative_path(metadata["language_configuration"])
    language = json.loads(_source_path(source, str(language_path)).read_text())
    language_manifest_path = language_path.parent / _relative_path(language["weights"])
    language_manifest = json.loads(_source_path(source, str(language_manifest_path)).read_text())
    resources += [str(language_manifest_path),
                  str(language_manifest_path.parent / _relative_path(language_manifest["file"]))]

    speaker_path = _relative_path(metadata["speaker_configuration"])
    speaker = json.loads(_source_path(source, str(speaker_path)).read_text())
    speaker_manifest_path = speaker_path.parent / "speaker-network.json"
    speaker_manifest = json.loads(_source_path(source, str(speaker_manifest_path)).read_text())
    resources += [str(speaker_manifest_path),
                  str(speaker_manifest_path.parent / _relative_path(speaker_manifest["weights"]))]

    audio_path = _relative_path(metadata["audio_configuration"])
    audio = json.loads(_source_path(source, str(audio_path)).read_text())
    resources += [str(audio_path.parent / _relative_path(audio[key]))
                  for key in ("resources", "resource_data")]
    assets = [str(audio_path.parent / _relative_path(asset["name"])) for asset in audio["assets"]]
    if (metadata.get("schema_version") != 1
            or language.get("modelFamily") != "ming_3_tts_tiny_language"
            or language_manifest.get("modelFamily") != "ming_3_tts_tiny_language"
            or speaker.get("model_family") != "campPlusSpeaker"
            or speaker_manifest.get("modelFamily") != "ming_3_tts_tiny_speaker"
            or audio.get("model_family") != "mingTinyTTSAudio"
            or not metadata.get("builtin_voices") or not assets):
        raise ValueError("Incomplete or mismatched Tiny runtime metadata")
    resources += [name for name in ("added_tokens.json", "upstream-config.json")
                  if (source / name).is_file()]
    resources += ["LICENSE", "CODE-LICENSE", "NOTICE"]
    return assets, resources


def package_contents(source: Path):
    metadata = json.loads(_source_path(source, "metadata.json").read_text())
    family = metadata["model_family"]
    resources = ["metadata.json"]
    if family in ["kokoro", "paradee"]:
        assets = metadata["model_names"]
        resources += ["cpu.json", "cpu.f16" if metadata.get("cpu_storage") == "float16" else "cpu.f32"]
        if family == "kokoro":
            resources += [voice + ".f32" for voice in metadata["voices"]]
        else:
            head = metadata["head"]
            version = metadata.get("model_version")
            expected = {"1.0": ("istft_phase_corrected", "vocoder"),
                        "1.1": ("source_filter_v2", "head")}.get(version)
            if (metadata.get("schema_version") != 2 or expected is None
                    or head.get("architecture") != expected[0]
                    or assets != ["text", "prosody", "acoustic", expected[1]]
                    or metadata.get("frontend", {}).get("directory") != "frontend"):
                raise ValueError("Unsupported Paradee runtime contract")
            if version == "1.1":
                if (head.get("resource_layout") != "signal.json"
                        or head.get("resource_data") != "signal.f32"):
                    raise ValueError("Unsupported Paradee signal resources")
                resources += ["signal.json", "signal.f32"]
            resources += ["frontend"]
    elif family == "pocket":
        assets = ["language", "codec", "voice_encoder"]
        resources += ["tokenizer.json", "embeddings.f16", "input-projection.f32",
                      "bos.f32"]
        resources += [voice + suffix for voice in metadata["voices"] for suffix in ["-keys.f16", "-values.f16"]]
        if metadata["voice_encoder"]["insert_bos"]:
            resources.append("voice-bos.f16")
    elif family == "mingTTS":
        assets = [asset["name"] for asset in metadata["assets"]]
        resources += ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                      "added_tokens.json", "embeddings.f16", "resources.json", "resources.f32",
                      "frontend", "upstream-config.json"]
    elif family == "mingTinyTTS":
        assets, tiny_resources = _tiny_contents(source, metadata)
        resources += tiny_resources
    elif family == "moss_audio_tokenizer_decoder":
        assets = [group["name"] for group in metadata["groups"]]
        resources += ["boundary.json", "boundary.f32"]
    else:
        raise ValueError("Unsupported TTS family: " + family)
    resources += [name for name in ["LICENSE", "CODE-LICENSE", "NOTICE"] if (source / name).is_file() and name not in resources]
    if len(set(resources)) != len(resources) or len(set(assets)) != len(assets):
        raise ValueError("Duplicate runtime resource or model asset")
    for name in resources:
        path = _source_path(source, name)
        if not path.is_file() and not (family in ("mingTTS", "paradee") and name == "frontend" and path.is_dir()):
            raise ValueError("Expected a runtime file: " + name)
    for name in assets:
        if not _source_path(source, name + ".aimodel").is_dir():
            raise ValueError("Expected a Core AI asset: " + name)
        for leaf in ("main.mlirb", "main.hash", "metadata.json"):
            if not _source_path(source, name + ".aimodel/" + leaf).is_file():
                raise ValueError("Expected a Core AI graph file: " + name + "/" + leaf)
    return assets, resources


def _package_asset(source: Path, output: Path, name: str):
    # Numerical authoring is only needed for actual graph rewriting. Resource
    # selection and fixture-based packaging tests do not load an ML runtime.
    from coreai.authoring import AIModelAsset
    from coreai_torch.debugging.debug_info import strip_debug_info

    asset = AIModelAsset.load(source)
    before = str(asset.summary())
    program = asset.program
    strip_debug_info(program)
    result = program.save_asset(output, metadata=asset.metadata)
    assert before == str(result.summary()), name
    raw = (output / "main.mlirb").read_bytes()
    assert b"/users/" not in raw.lower(), name
    digest = hashlib.sha256(raw).digest()
    assert digest == (output / "main.hash").read_bytes(), name
    record = {"asset": name, "bytes": len(raw), "signatures_and_statistics_unchanged": True}
    print(name, len(raw), "bytes; signatures and operation statistics unchanged", flush=True)
    del asset, program, result, raw
    gc.collect()
    return record


def package(source: Path, output: Path):
    assets, resources = package_contents(source)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Distribution output must be outside the source bundle")
    output.mkdir(parents=True, exist_ok=False)
    for name in resources:
        target = output / _relative_path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        resource = _source_path(source, name)
        if resource.is_dir():
            target.mkdir(exist_ok=False)
            # Copy the directory's contents to its explicit runtime location;
            # do not let rsync infer whether the destination names a parent.
            subprocess.run(["rsync", "-a", "--", str(resource) + "/", str(target) + "/"], check=True)
        else:
            subprocess.run(["rsync", "-a", "--", str(resource), str(target)], check=True)
    records = []
    for name in assets:
        target = output / (name + ".aimodel")
        target.parent.mkdir(parents=True, exist_ok=True)
        records.append(_package_asset(_source_path(source, name + ".aimodel"), target, name))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    records = package(args.source, args.output)
    args.report.write_text(json.dumps(records, indent=2) + "\n")
