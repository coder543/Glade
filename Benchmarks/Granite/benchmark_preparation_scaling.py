"""Scale preparation to 16 assets with system-wide memory monitoring and stops.

Only the benchmark's process group is terminated if a guard trips. Compiler
services are observed through ps and are never killed. OS memory estimates and
per-process accounting are recorded separately, not added as physical usage.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

from memory import Usage, libproc

GIB = 1024**3


def sample(pid=None):
    vm = subprocess.check_output(['vm_stat'], text=True)
    page = int(re.search(r'page size of (\d+) bytes', vm)[1])
    pages = {key.strip('"'): int(value) for key, value in re.findall(r'^([^:\n]+):\s+(\d+)\.', vm, re.MULTILINE)}
    pressure = int(subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True))
    swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
    used = re.search(r'used = ([0-9.]+)([MGT])', swap)
    swap_bytes = int(float(used[1]) * {'M': 1024**2, 'G': GIB, 'T': 1024**4}[used[2]])
    process = {}
    if pid:
        usage = Usage()
        if libproc.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
            process = dict(footprint_bytes=usage.footprint, resident_bytes=usage.resident)
    compilers = []
    for line in subprocess.check_output(['ps', '-axo', 'pid=,rss=,pcpu=,comm='], text=True).splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[3].endswith('/ANECompilerService'):
            compilers.append(dict(pid=int(fields[0]), rss_bytes=int(fields[1])*1024, cpu_percent=float(fields[2])))
    return dict(monotonic=time.monotonic(), pressure_level=pressure, swap_used_bytes=swap_bytes,
                swapout_bytes=pages['Swapouts']*page, compressor_bytes=pages['Pages occupied by compressor']*page,
                free_bytes=pages['Pages free']*page,
                available_estimate_bytes=sum(pages[k] for k in ['Pages free', 'Pages inactive', 'Pages speculative'])*page,
                client=process, compilers=compilers, local_free_bytes=shutil.disk_usage('/').free)


def guard(now, baseline):
    if now['pressure_level'] != 1:
        return 'system memory pressure is no longer normal'
    if now['available_estimate_bytes'] < 2.5*GIB:
        return 'available-memory estimate fell below 2.5 GiB'
    if now['swap_used_bytes'] - baseline['swap_used_bytes'] > 512*1024**2:
        return 'swap use grew by more than 512 MiB'
    if now['swapout_bytes'] - baseline['swapout_bytes'] > 256*1024**2:
        return 'more than 256 MiB of new swapouts'
    if now['client'].get('footprint_bytes', 0) > 2*GIB:
        return 'client footprint exceeded 2 GiB'
    before = sum(x['rss_bytes'] for x in baseline['compilers'])
    if sum(x['rss_bytes'] for x in now['compilers']) > 6*GIB:
        return 'compiler-service RSS exceeded 6 GiB'
    if sum(x['rss_bytes'] for x in now['compilers']) - before > 3*GIB:
        return 'compiler-service RSS grew by more than 3 GiB'
    if now['local_free_bytes'] < 12*GIB:
        return 'local free storage fell below 12 GiB'
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['binary', 'manifest', 'local-work', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--executor', choices=['cooperative', 'dispatch'], default='cooperative')
    p.add_argument('--levels', nargs='+', type=int, choices=[1, 2, 4, 8, 16], default=[1, 4, 8, 16])
    p.add_argument('--rounds', type=int, choices=[1, 2], default=2)
    p.add_argument('--reference-hash', help='Previously validated serial final hidden/pool SHA256')
    p.add_argument('--reuse-local-work', action='store_true', help='Verify and reuse existing local source copies')
    args = p.parse_args()
    assert 1 in args.levels or args.reference_hash, 'a serial reference is required'
    assert args.levels == sorted(set(args.levels)), 'levels must be unique and ascending'
    initial = sample()
    assert initial['pressure_level'] == 1 and initial['available_estimate_bytes'] >= 4*GIB, 'insufficient starting headroom'
    spec = json.loads(args.manifest.read_text())
    assert spec['layers'] == 4
    args.local_work.mkdir(parents=True, exist_ok=args.reuse_local_work)
    args.output.mkdir(parents=True, exist_ok=False)
    assets = args.local_work/'assets'
    assets.mkdir(exist_ok=args.reuse_local_work)
    for index in range(16):
        name = f'encoder_{index}.aimodel'
        source, target = Path(spec['base'])/name, assets/name
        if args.reuse_local_work:
            sources = {x.relative_to(source) for x in source.rglob('*') if x.is_file()}
            assert sources == {x.relative_to(target) for x in target.rglob('*') if x.is_file()}
            for relative in sources:
                with (source/relative).open('rb') as a, (target/relative).open('rb') as b:
                    assert hashlib.file_digest(a, 'sha256').digest() == hashlib.file_digest(b, 'sha256').digest()
        else:
            shutil.copytree(source, target)
    for name in [x['path'] for x in spec['inputs'].values()] + [spec['expected']]:
        target = (args.manifest.parent/name).resolve()
        if args.reuse_local_work:
            assert (args.local_work/name).resolve() == target
        else:
            (args.local_work/name).symlink_to(target)
    spec.update(base=str(assets.resolve()), preparation_layers=16, prediction_iterations=3)
    manifest = args.local_work/'manifest.json'
    manifest.write_text(json.dumps(spec, indent=2)+'\n')
    results, reference_hash = [], args.reference_hash
    report = dict(initial_memory=initial, results=results, complete=False,
                  executor=args.executor, requested_levels=args.levels,
                  external_serial_reference_sha256=args.reference_hash,
                  original_manifest=str(args.manifest), local_manifest=str(manifest),
                  scope='The same 16 local fixed-shape encoder assets at every concurrency. Public cache clearing only. All 16 layers execute after preparation, including self-conditioning and pooling; the first four use an FP32 oracle. Final hidden/pool bytes must match serial. Memory sampled about once per second through validation; preparation-only peaks are selected by monotonic timestamps. Available estimate is free+inactive+speculative pages, not guaranteed allocatable memory. Compiler RSS may include shared mappings; client footprint and RSS are separate metrics and are not additive with compiler RSS. Existing swap is recorded separately from changes. Guards stop only the benchmark process group.')

    def save():
        report['median_preparation_seconds'] = {str(n): statistics.median(x['preparation_seconds'] for x in results if x['concurrency'] == n)
            for n in sorted({x['concurrency'] for x in results})}
        (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')

    save()
    orders = [args.levels, list(reversed(args.levels))][:args.rounds]
    for block, order in enumerate(orders):
        for limit in order:
            baseline = sample()
            reason = guard(baseline, initial)
            if reason or baseline['available_estimate_bytes'] < 4*GIB:
                report['safety_stop'] = reason or 'less than 4 GiB starting available-memory estimate'
                save()
                raise RuntimeError(report['safety_stop'])
            name = f'round-{block+1}-concurrency-{limit}'
            output = args.output/f'{name}.json'
            command = [sys.executable, str(Path(__file__).with_name('run_clean.py')), str(args.binary),
                       str(manifest), str(output), '--concurrency', str(limit), '--executor', args.executor, '--rebuild-cache']
            samples = [baseline]
            with (args.output/f'{name}.log').open('w') as log, (args.output/f'{name}-memory.jsonl').open('w') as telemetry:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while child.poll() is None:
                        now = sample(child.pid)
                        samples.append(now)
                        telemetry.write(json.dumps(now)+'\n'); telemetry.flush()
                        reason = guard(now, baseline) or guard(now, initial)
                        if reason:
                            report['safety_stop'] = dict(case=name, reason=reason, sample=now)
                            save()
                            raise RuntimeError(f'{name}: {reason}')
                        time.sleep(1)
                    if child.returncode:
                        raise RuntimeError(f'{name}: exit {child.returncode}; see log')
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
            detail = json.loads(output.read_text())
            assert detail['prepared_layers'] == 16
            with output.with_suffix('.json.f16').open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if reference_hash is None:
                reference_hash = digest
            assert digest == reference_hash, f'{name}: output differs from serial'
            start = detail['preparation_started_uptime']
            end = start + detail['preparation_seconds']
            preparation_samples = [x for x in samples if start <= x['monotonic'] <= end]
            assert preparation_samples, 'telemetry clocks do not align with preparation'
            metrics = dict(
                peak_client_footprint_bytes=max(x['client'].get('footprint_bytes', 0) for x in preparation_samples),
                peak_client_resident_bytes=max(x['client'].get('resident_bytes', 0) for x in preparation_samples),
                compiler_rss_before_bytes=sum(x['rss_bytes'] for x in baseline['compilers']),
                peak_compiler_rss_bytes=max(sum(c['rss_bytes'] for c in x['compilers']) for x in preparation_samples),
                minimum_available_estimate_bytes=min(x['available_estimate_bytes'] for x in samples),
                peak_compressor_bytes=max(x['compressor_bytes'] for x in samples),
                maximum_swap_growth_bytes=max(0, max(x['swap_used_bytes'] for x in samples)-baseline['swap_used_bytes']),
                new_swapout_bytes=max(x['swapout_bytes'] for x in samples)-baseline['swapout_bytes'],
                maximum_pressure_level=max(x['pressure_level'] for x in samples))
            results.append(dict(round=block+1, concurrency=limit, preparation_seconds=detail['preparation_seconds'],
                                maximum_overlapping_loads=detail['maximum_overlapping_loads'],
                                output_sha256=digest, matches_serial=True, memory=metrics,
                                thermal_before=detail['thermal_before_preparation'], thermal_after=detail['thermal_after_preparation']))
            save()
            print(name, detail['preparation_seconds'], 'seconds,', detail['maximum_overlapping_loads'],
                  'overlapping loads', json.dumps(metrics), flush=True)
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
