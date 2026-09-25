"""Same 20-second waveform, forward/reverse order of editor capacities.

Compilation/load and warmup are reported separately by the native harness.
Every other model component and the complete audio/transcript context stay fixed.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--runs', type=int, default=10)
    args = p.parse_args()
    results = args.root/'end-to-end'
    results.mkdir(exist_ok=False)
    capacities = [288, 448, 576, 1024]
    reports = {s: [] for s in capacities}
    transcripts = set()
    for block, order in enumerate([capacities, capacities[::-1]]):
        for size in order:
            bundle = args.baseline if size == 1024 else args.root/str(size)
            output = results/f'{size}-{block}.json'
            command = [sys.executable, str(Path(__file__).with_name('run_clean.py')), str(args.native),
                       '--model', str(bundle), '--audio', str(args.audio), '--warmup', str(args.audio),
                       '--output', str(output), '--runs', str(args.runs)]
            print('Benchmark', size, 'block', block, flush=True)
            with output.with_suffix('.log').open('w') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            report = json.loads(output.read_text())
            assert all(len(run['segments']) == 1 and run['editor_capacity_retries'] == 0 for run in report['runs'])
            transcripts.update(run['text'] for run in report['runs'])
            reports[size].append(report)
            print(size, 'load', report['load_seconds'], 'median', statistics.median(run['seconds'] for run in report['runs']), flush=True)
    rows = []
    for size, blocks in reports.items():
        values = [run['seconds'] for block in blocks for run in block['runs']]
        rows.append(dict(capacity=size, seconds=values, median_seconds=statistics.median(values),
                         load_seconds=[b['load_seconds'] for b in blocks],
                         thermal=[[b['thermal_start'],b['thermal_end']] for b in blocks]))
    (results/'summary.json').write_text(json.dumps(dict(rows=rows, all_transcripts_identical=len(transcripts)==1,
        scope='Same entire 20s JFK recording; same encoder/projector/head assets and quantization; editor capacity alone differs. Two order-reversed blocks, each with one warmup. Includes file IO and full transcription, excludes loading and warmup.'), indent=2)+'\n')
    print('All transcripts identical:', len(transcripts)==1, flush=True)


if __name__ == '__main__':
    main()
