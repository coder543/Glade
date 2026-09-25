"""Inspect this benchmark's Core AI cache without loading or running a model.

The OS-owned manifest format is diagnostic, not a runtime dependency. This
reports source/cache storage and compiler placement claims; use Instruments
for actual execution. Private ANE driver caches and resident memory are outside
this audit's scope.
"""
import argparse
import json
from pathlib import Path
import plistlib


def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def audit(bundle, cache):
    records = []
    for source in sorted(bundle.glob("*.aimodel")):
        key = (source / "main.hash").read_bytes().hex()
        compiled = cache / key
        record = dict(component=source.stem, source_bytes=size(source),
                      source_hash=key, cache_present=compiled.is_dir(),
                      cache_bytes=size(compiled), specializations=[])
        for manifest in sorted(compiled.rglob("manifest.plist")):
            content = plistlib.loads(manifest.read_bytes())
            for version, package in content.get("Package Version", {}).items():
                functions = {}
                for module in package.get("Optimized Modules", {}).values():
                    for function, attributes in module.get("Entry Function Attributes", {}).items():
                        functions[function] = dict(
                            fully_placed_on_ane="mps.fullyPlacedOnANE" in attributes,
                            no_gpu_activity="mps.noGPUActivity" in attributes)
                payloads = [dict(name=str(p.relative_to(manifest.parent)), bytes=p.stat().st_size)
                            for p in manifest.parent.rglob("resources.bin")]
                record["specializations"].append(dict(
                    manifest=str(manifest), version=version,
                    gpu_adapter_present=package.get("GPU adapter present"),
                    unique_constant_resources=len(package.get("Resource Offsets", {})),
                    weight_payloads=payloads, functions=functions))
        records.append(record)
    return dict(bundle=str(bundle), cache=str(cache), source_bundle_bytes=size(bundle),
                compiled_cache_bytes=sum(r["cache_bytes"] for r in records),
                scope="Source assets and this process's Core AI cache only; not private driver storage or resident memory",
                components=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True,
                        help="OS-build/process directory under ~/Library/Caches/coreai-cache")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.bundle, args.cache)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for component in result["components"]:
        functions = [v for s in component["specializations"] for v in s["functions"].values()]
        print(component["component"], "source MB", round(component["source_bytes"] / 1e6, 2),
              "cache MB", round(component["cache_bytes"] / 1e6, 2),
              "compiler fully-ANE flags", sum(f["fully_placed_on_ane"] for f in functions), "/", len(functions))


if __name__ == "__main__":
    main()
