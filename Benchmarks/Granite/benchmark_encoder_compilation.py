"""Compare public-cache-cleared and cached preparation of fused/split prefixes.

All assets are copied to local storage before timing. Runs are sequential, each
in a fresh process, alternating layer count and preparation order. The Swift
probe validates real-speech outputs outside preparation/inference timers.
"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


def byte_count(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--manifests', type=Path, nargs='+', required=True)
    p.add_argument('--local-work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=4)
    args = p.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        p.error('use an even number of rounds, at least two, to balance preparation order')
    args.local_work.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = {}
    assets = []
    for source in args.manifests:
        spec = json.loads(source.read_text())
        count = spec['layers']
        assert count in [2, 4] and count not in manifests
        root = args.local_work/f'layers-{count}'
        root.mkdir()
        base = root/'split'
        base.mkdir()
        split_bytes = 0
        for index in range(count):
            origin = Path(spec['base'])/f'encoder_{index}.aimodel'
            target = base/origin.name
            shutil.copytree(origin, target)
            split_bytes += byte_count(target)
        fused = root/'fused.aimodel'
        shutil.copytree(spec['asset'], fused)
        for name in [s['path'] for s in spec['inputs'].values()] + [spec['expected']]:
            target = root/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to((source.parent/name).resolve())
        spec.update(asset=str(fused.resolve()), base=str(base.resolve()))
        manifest = root/'manifest.json'
        manifest.write_text(json.dumps(spec, indent=2)+'\n')
        manifests[count] = manifest
        assets.append(dict(layers=count, original_manifest=str(source),
                           local_manifest=str(manifest), split_source_bytes=split_bytes,
                           fused_source_bytes=byte_count(fused)))
    results = []

    def save():
        medians = {}
        for count in manifests:
            medians[str(count)] = {}
            for policy in ['public-cache-cleared', 'cached']:
                rows = [r for r in results if r['layers'] == count and r['policy'] == policy]
                if rows:
                    medians[str(count)][policy] = {
                        mode: statistics.median(r[mode+'_seconds'] for r in rows)
                        for mode in ['split', 'fused']}
        (args.output/'summary.json').write_text(json.dumps(dict(
            assets=assets, results=results, median_preparation_seconds=medians,
            rounds=args.rounds, complete=len(results) == len(manifests)*2*args.rounds,
            scope='Local source assets; fresh process for each run. Public-cache-cleared uses AIModelCache.deleteEntry only in the benchmark namespace; lower-level system compiler caches are not forcibly cleared. Preparation includes AIModel creation and loadFunction; excludes input loading, cache deletion and inference. Layer count and fused/split preparation order alternate by round. Each cleared run is followed immediately by a fresh-process cached run. Real-speech outputs must be finite and pass the FP32 oracle. Prefixes are not complete models; placement is measured separately.'), indent=2)+'\n')

    save()
    counts = sorted(manifests)
    for block in range(args.rounds):
        for count in counts if block % 2 == 0 else counts[::-1]:
            for policy in ['public-cache-cleared', 'cached']:
                name = f'round-{block+1}-layers-{count}-{policy}'
                output = args.output/f'{name}.json'
                command = [sys.executable, str(Path(__file__).with_name('run_clean.py')),
                           str(args.binary), str(manifests[count]), str(output)]
                if policy == 'public-cache-cleared':
                    command.append('--rebuild-cache')
                if block % 2:
                    command.append('--fused-first')
                with (args.output/f'{name}.log').open('w') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                report = json.loads(output.read_text())
                assert report['fused_exactly_matches_split'], f'{name}: fused/split numerical mismatch'
                preparation = report['preparation_seconds']
                record = dict(round=block+1, layers=count, policy=policy,
                              split_seconds=sum(v for k, v in preparation.items() if k.startswith('split_')),
                              fused_seconds=preparation['fused'],
                              preparation_order=report['preparation_order'],
                              fused_exactly_matches_split=report['fused_exactly_matches_split'],
                              fused_vs_split_relative_rms=report['fused_vs_split_relative_rms'],
                              worst_relative_rms_vs_fp32=report['worst_relative_rms_vs_fp32'],
                              thermal_before_preparation=report['thermal_before_preparation'],
                              thermal_start=report['thermal_start'], thermal_end=report['thermal_end'])
                results.append(record)
                save()
                print(name, 'split', record['split_seconds'], 'fused', record['fused_seconds'],
                      'exact match', record['fused_exactly_matches_split'], flush=True)


if __name__ == '__main__':
    main()
