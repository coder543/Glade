"""Package qualified TTS graphs, preserving computation and runtime metadata."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil

from coreai.authoring import AIModelAsset
from coreai_torch.debugging.debug_info import strip_debug_info


def package(source: Path, output: Path):
    metadata = json.loads((source / "metadata.json").read_text())
    family = metadata["model_family"]
    resources = ["metadata.json"]
    if family in ["kokoro", "paradee"]:
        assets = metadata["model_names"]
        resources += ["cpu.json", "cpu.f16" if metadata.get("cpu_storage") == "float16" else "cpu.f32"]
        if family == "kokoro":
            resources += [voice + ".f32" for voice in metadata["voices"]]
    elif family == "pocket":
        assets = ["language", "codec"]
        resources += ["tokenizer.json", "embeddings.f16", "input-projection.f32",
                      "bos.f32"]
        resources += [voice + suffix for voice in metadata["voices"] for suffix in ["-keys.f16", "-values.f16"]]
    elif family == "moss_audio_tokenizer_decoder":
        assets = [group["name"] for group in metadata["groups"]]
        resources += ["boundary.json", "boundary.f32"]
    else:
        raise ValueError("Unsupported TTS family: " + family)
    resources += [name for name in ["LICENSE", "CODE-LICENSE"] if (source / name).is_file()]
    output.mkdir(parents=True, exist_ok=False)
    for name in resources:
        shutil.copyfile(source / name, output / name)
    records = []
    for name in assets:
        asset = AIModelAsset.load((source / (name + ".aimodel")).resolve(strict=True))
        before = str(asset.summary())
        program = asset.program
        strip_debug_info(program)
        result = program.save_asset(output / (name + ".aimodel"), metadata=asset.metadata)
        assert before == str(result.summary()), name
        raw = (output / (name + ".aimodel") / "main.mlirb").read_bytes()
        assert b"/users/" not in raw.lower(), name
        digest = hashlib.sha256(raw).digest()
        assert digest == (output / (name + ".aimodel") / "main.hash").read_bytes(), name
        records.append({"asset": name, "bytes": len(raw), "signatures_and_statistics_unchanged": True})
        print(name, len(raw), "bytes; signatures and operation statistics unchanged", flush=True)
        del asset, program, result, raw
        gc.collect()
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    records = package(args.source, args.output)
    args.report.write_text(json.dumps(records, indent=2) + "\n")
