"""Explicit real-model diagnostic: isolate W8 stages in a validated FP16 bundle.

Results are accuracy diagnostics, not precision-labelled performance benchmarks.
Symlinks share existing assets, avoiding duplicate multi-gigabyte intermediates.
"""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", "--fp16", dest="base", type=Path, required=True)
    p.add_argument("--quantized", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--executable", type=Path, required=True)
    args = p.parse_args()
    cases = {"w8-head": {"editor_head"},
             "w8-editor": {f"editor_{i}" for i in range(0, 40, 8)},
             "w8-encoder": {"encoder", "ctc_head"}, "w8-projector": {"projector"}}
    for name, parts in cases.items():
        dest = args.output / name
        dest.mkdir(parents=True, exist_ok=True)
        for child in args.base.iterdir():
            target = (args.quantized if child.stem in parts else args.base) / child.name
            link = dest / child.name
            if not link.exists():
                link.symlink_to(target.resolve())
        with (args.output / (name + ".log")).open("w") as stream:
            subprocess.run([str(args.executable), "--model", str(dest), "--audio", str(args.audio),
                            "--runs", "1", "--output", str(dest / "result.json")],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = json.loads((dest / "result.json").read_text())
        result["diagnostic_only"] = True
        result["quantized_components"] = sorted(parts)
        result["base_bundle"] = str(args.base)
        result["quantized_bundle"] = str(args.quantized)
        result.pop("weight_precision", None)
        result.pop("activation_precision", None)
        (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, "DRAFT", result["warmup_draft"], "FINAL", result["warmup_text"], flush=True)


if __name__ == "__main__":
    main()
