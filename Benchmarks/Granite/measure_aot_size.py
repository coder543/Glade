"""Measure architecture-specific Core AI AoT outputs without assuming ANE success.

Compilation is sequential. Compiler logs, per-file sizes and source hashes are
retained in the report directory. Failed ANE placement can still produce an asset
and exit zero; --measure-fallbacks explicitly permits measuring those outputs.
Only named diagnostic assets are retained, avoiding a large unused fallback bundle.
"""
import argparse
import json
from pathlib import Path
import plistlib
import shutil
import subprocess
import time


def files(path):
    return {str(p.relative_to(path)): p.stat().st_size for p in path.rglob('*') if p.is_file()}


def placement_metadata(path):
    functions = {}
    for manifest in path.rglob('manifest.plist'):
        data = plistlib.loads(manifest.read_bytes())
        for package in data.get('Package Version', {}).values():
            for module in package.get('Optimized Modules', {}).values():
                for name, attrs in module.get('Entry Function Attributes', {}).items():
                    functions[name] = dict(fully_ane='mps.fullyPlacedOnANE' in attrs,
                                           no_gpu='mps.noGPUActivity' in attrs)
    return dict(functions=functions, ane_region_files=[str(p.relative_to(path)) for p in path.rglob('*')
                                                      if p.is_file() and 'ANE_region' in p.name],
                note='Compiler package metadata only; actual execution requires an Instruments trace.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'work', 'report']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--architecture', required=True)
    parser.add_argument('--measure-fallbacks', action='store_true')
    parser.add_argument('--reuse-existing', action='store_true')
    parser.add_argument('--keep', nargs='*', default=['encoder_0', 'editor_0'])
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    logs = args.report/'logs'
    logs.mkdir(exist_ok=True)
    sources = sorted(args.source.glob('*.aimodel'))
    assert len(sources) == 59, f'expected the validated 59-asset Granite bundle, found {len(sources)}'
    source_bytes = sum(sum(files(p).values()) for p in sources)
    with (args.source/'SHA256.json').open() as f:
        payload_bytes = sum(r['bytes'] for r in json.load(f))
    report = dict(architecture=args.architecture, platform='macOS', minimum_os='27.0',
                  preferred_compute='neural-engine', source=str(args.source),
                  compiler=subprocess.check_output(['xcrun', 'coreai-build', '--version'], text=True).strip(),
                  source_asset_bytes=source_bytes, source_payload_bytes=payload_bytes,
                  unchanged_resource_bytes=payload_bytes-source_bytes, components=[], complete=False,
                  scope='Logical uncompressed file bytes. All 59 Granite assets; embeddings, tokenizer, licenses and CPU Silero remain unchanged. Exit zero does not establish ANE compilation. This is a size experiment, not a validated distributable bundle.')
    def save():
        report['aot_asset_bytes'] = sum(r['aot_bytes'] for r in report['components'])
        report['bundle_equivalent_bytes'] = report['aot_asset_bytes']+report['unchanged_resource_bytes']
        pending = args.report/'summary.pending.json'
        pending.write_text(json.dumps(report, indent=2)+'\n')
        pending.replace(args.report/'summary.json')
    save()
    for index, source in enumerate(sources):
        name = source.stem
        target = args.work/f'{name}.{args.architecture}.aimodelc'
        log = logs/f'{name}.log'
        command = ['xcrun', 'coreai-build', 'compile', str(source), '--platform', 'macOS',
                   '--min-deployment-version', '27.0', '--preferred-compute', 'neural-engine',
                   '--architecture', args.architecture, '--output', str(target)]
        reused = target.exists()
        seconds = None
        if reused:
            if not args.reuse_existing:
                raise FileExistsError(target)
        else:
            begin = time.perf_counter()
            with log.open('w') as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
            seconds = time.perf_counter()-begin
        source_hash = (source/'main.hash').read_bytes().hex()
        metadata = json.loads((target/'metadata.json').read_text())
        assert metadata['sourceHash'].lower() == source_hash, name
        entries = files(target)
        placement = placement_metadata(target)
        text = log.read_text() if log.exists() else None
        failure = 'ANECCompileOffline() failed' in text if text is not None else None
        record = dict(component=name, command=command, source_hash=source_hash,
                      source_bytes=sum(files(source).values()), aot_bytes=sum(entries.values()),
                      files=entries, placement=placement, compile_seconds=seconds,
                      reused=reused, offline_ane_failure=failure, retained=name in args.keep)
        report['components'].append(record)
        save()
        print(index+1, '/', len(sources), name, 'bytes', record['aot_bytes'],
              'offline ANE failure', failure, 'seconds', seconds, flush=True)
        if failure and not args.measure_fallbacks:
            raise RuntimeError(f'{name}: ANE compilation failed despite compiler exit zero; see {log}')
        if name not in args.keep:
            shutil.rmtree(target)
    report['complete'] = True
    save()
    print('Total AoT asset bytes', report['aot_asset_bytes'], 'bundle equivalent', report['bundle_equivalent_bytes'], flush=True)


if __name__ == '__main__':
    main()
