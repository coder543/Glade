"""Alternate padding policies in one prepared runtime, checking the full transcript."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['binary', 'model', 'audio', 'warmup', 'reference', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--vad', type=Path)
    args = p.parse_args()
    metadata = json.loads((args.model/'metadata.json').read_text())
    if not metadata.get('encoder_tile_buckets') or metadata.get('encoder_halo') != 0:
        p.error('requires shared whole-chunk encoder shapes')
    reference = json.loads(args.reference.read_text())['runs'][0]
    def fingerprint(run):
        return [(s['start_sample'], s['end_sample'], s['token_ids']) for s in run['segments']]
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output/'runs.json'
    command = [sys.executable, str(Path(__file__).with_name('run_clean.py')), str(args.binary),
               '--model', str(args.model), '--audio', str(args.audio), '--warmup', str(args.warmup),
               '--compare-encoder-shapes', '--output', str(output)]
    if args.vad:
        command += ['--vad', str(args.vad)]
    with (args.output/'run.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads(output.read_text())
    assert report['encoder_shape_comparison']
    runs = report['runs']
    assert [r['encoder_shape_mode'] for r in runs] == ['fixed', 'selected', 'selected', 'fixed', 'fixed', 'selected']
    results = []
    for index, run in enumerate(runs):
        assert fingerprint(run) == fingerprint(reference), f'run {index+1}: token/boundary mismatch'
        assert run['consumed_samples'] == reference['consumed_samples']
        results.append(dict(block=index//2+1, mode=run['encoder_shape_mode'], seconds=run['seconds'],
                            encoder_shape_counts=run['encoder_shape_counts'], editor_shape_counts=run['editor_shape_counts'],
                            tokens_and_boundaries_match=True, thermal_start=run['thermal_start'], thermal_end=run['thermal_end']))
    medians = {m: statistics.median(r['seconds'] for r in results if r['mode'] == m) for m in ['fixed', 'selected']}
    summary = dict(results=results, median_seconds=medians, reference=str(args.reference),
                   load_seconds=report['load_seconds'], memory_bytes=report['memory_bytes'],
                   scope='One prepared runtime with all functions retained for both modes. One full-recording warmup before timing, plus a 20-second warmup before every measurement. Three alternating fixed/selected blocks. Preparation and warmups excluded. Every token, boundary and sample count matches the reference. Lifetime peak memory includes both modes and cannot be attributed per mode.')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
