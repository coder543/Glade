"""Balanced public-API preparation concurrency experiment on four real layers."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--local-work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    assert spec['layers'] == 4
    args.local_work.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=False)
    assets = args.local_work/'assets'
    assets.mkdir()
    for index in range(4):
        name = f'encoder_{index}.aimodel'
        shutil.copytree(Path(spec['base'])/name, assets/name)
    for name in [x['path'] for x in spec['inputs'].values()] + [spec['expected']]:
        (args.local_work/name).symlink_to((args.manifest.parent/name).resolve())
    spec['base'] = str(assets.resolve())
    manifest = args.local_work/'manifest.json'
    manifest.write_text(json.dumps(spec, indent=2)+'\n')
    results = []
    reference_hash = None
    for block, order in enumerate([[1, 2, 4], [4, 2, 1]]):
        for limit in order:
            name = f'round-{block+1}-concurrency-{limit}'
            output = args.output/f'{name}.json'
            log = args.output/f'{name}.log'
            command = ['/usr/bin/time', '-l', sys.executable,
                       str(Path(__file__).with_name('run_clean.py')), str(args.binary),
                       str(manifest), str(output), '--concurrency', str(limit), '--rebuild-cache']
            with log.open('w') as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            report = json.loads(output.read_text())
            values = output.with_suffix('.json.f16')
            with values.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if reference_hash is None:
                reference_hash = digest
            assert digest == reference_hash, f'{name}: output bytes changed'
            metrics = {}
            for field in ['maximum resident set size', 'peak memory footprint']:
                match = re.search(r'^\s*(\d+)\s+'+field+r'\s*$', log.read_text(), re.MULTILINE)
                if match:
                    metrics[field.replace(' ', '_')] = int(match.group(1))
            results.append(dict(round=block+1, concurrency=limit,
                                preparation_seconds=report['preparation_seconds'],
                                output_sha256=digest, matches_serial=True,
                                client_memory_bytes=metrics,
                                thermal_before=report['thermal_before_preparation'],
                                thermal_after=report['thermal_after_preparation'],
                                thermal_end=report['thermal_end']))
            medians = {str(n): statistics.median(x['preparation_seconds'] for x in results if x['concurrency'] == n)
                       for n in sorted({x['concurrency'] for x in results})}
            (args.output/'summary.json').write_text(json.dumps(dict(
                results=results, median_preparation_seconds=medians, complete=len(results) == 6,
                original_manifest=str(args.manifest), local_manifest=str(manifest),
                scope='Four local fixed-shape encoder assets; two reverse-order rounds of 1/2/4 bounded async preparation requests. Processes run sequentially. Each clears only its own public cache entries; lower-level compiler caches are uncontrolled. Every process validates the FP32 oracle, and final output SHA256 must equal the serial reference. Memory counters describe client-process lifetime, not total compiler/driver memory. Placement is traced separately.'), indent=2)+'\n')
            print(name, report['preparation_seconds'], 'seconds; output SHA256 matches serial', flush=True)


if __name__ == '__main__':
    main()
