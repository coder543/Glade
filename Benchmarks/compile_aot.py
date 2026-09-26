"""Sequential public coreai-build experiments; exit zero is not ANE success.

Generated assets and complete compiler logs stay outside Git. A report records
each source hash, size, duration, return code, placement flags and offline ANE
regions. These diagnostics still require native execution/placement validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import subprocess
import time


def inventory(path):
    return {str(p.relative_to(path)): p.stat().st_size
            for p in path.rglob('*') if p.is_file()}


def placement(path):
    functions = {}
    for manifest in path.rglob('manifest.plist'):
        data = plistlib.loads(manifest.read_bytes())
        for package in data.get('Package Version', {}).values():
            for module in package.get('Optimized Modules', {}).values():
                for name, attributes in module.get('Entry Function Attributes', {}).items():
                    functions[name] = dict(fully_ane='mps.fullyPlacedOnANE' in attributes,
                        no_gpu='mps.noGPUActivity' in attributes)
    regions = [str(p.relative_to(path)) for p in path.rglob('*')
               if p.is_file() and 'ANE_region' in p.name]
    return dict(functions=functions, ane_region_files=regions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--architecture', required=True)
    p.add_argument('--platform', choices=['macOS', 'iOS', 'visionOS', 'tvOS', 'watchOS'], default='macOS')
    p.add_argument('--timeout', type=float, default=1200)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'summary.json').exists():
        raise FileExistsError(a.output/'summary.json')
    report = dict(compiler=subprocess.check_output(['xcrun', 'coreai-build', '--version'], text=True).strip(),
        architecture=a.architecture, platform=a.platform, components=[], complete=False,
        note='Compiler diagnostics only; source hashes, flags and region files do not prove runtime correctness or ANE execution.')
    def save():
        temporary = a.output/'summary.pending.json'
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(a.output/'summary.json')
    for i, source in enumerate(a.sources):
        name = f'{i:02d}-{source.parent.name}-{source.stem}'
        target = a.output/(name+f'.{a.architecture}.aimodelc')
        log = a.output/(name+'.log')
        if target.exists() or log.exists():
            raise FileExistsError(target)
        command = ['xcrun', 'coreai-build', 'compile', str(source.resolve()),
            '--platform', a.platform, '--min-deployment-version', '27.0',
            '--preferred-compute', 'neural-engine', '--architecture', a.architecture,
            '--output', str(target.resolve())]
        print('Compile', source, flush=True)
        start = time.perf_counter()
        timed_out = False
        with log.open('w') as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=a.timeout)
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = None
        diagnostics = []
        with log.open(errors='replace') as stream:
            for line in stream:
                if any(term in line for term in ('ANECCompileOffline', 'aneCompileStatus', 'error:', 'CompilationFailure')):
                    diagnostics.append(line[:400].strip())
        metadata = json.loads((target/'metadata.json').read_text()) if (target/'metadata.json').exists() else None
        source_hash = (source/'main.hash').read_bytes().hex()
        files = inventory(target)
        flags = placement(target)
        record = dict(source=str(source), command=command, source_hash=source_hash,
            source_bytes=sum(inventory(source).values()), compiled_bytes=sum(files.values()),
            files=files, seconds=time.perf_counter()-start, timed_out=timed_out,
            returncode=returncode, diagnostics=diagnostics[:30], diagnostic_count=len(diagnostics),
            log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(), metadata=metadata, placement=flags)
        if metadata:
            record['source_hash_matches'] = metadata.get('sourceHash', '').lower() == source_hash
        record['candidate_for_ane_validation'] = bool(returncode == 0 and not diagnostics and
            flags['functions'] and all(v['fully_ane'] and v['no_gpu'] for v in flags['functions'].values())
            and flags['ane_region_files'])
        report['components'].append(record)
        save()
        print('Finished', source.name, record['seconds'], 'seconds, bytes', record['compiled_bytes'],
            'ANE candidate', record['candidate_for_ane_validation'], flush=True)
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
