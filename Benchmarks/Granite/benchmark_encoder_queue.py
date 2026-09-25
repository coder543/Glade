"""Balanced full-recording encoder queue-depth sweep with token/boundary checks."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--warmup', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads((args.model/'metadata.json').read_text())
    if metadata.get('layout') != 'tiled-v1' or metadata.get('encoder_halo') != 0:
        p.error('queue comparison requires a whole-chunk encoder bundle')
    args.output.mkdir(parents=True, exist_ok=False)
    reference = json.loads(args.reference.read_text())['runs'][0]
    def fingerprint(run):
        return [(s['start_sample'], s['end_sample'], s['token_ids']) for s in run['segments']]
    results = []
    for block, depths in enumerate([[16, 4, 8, 1], [1, 8, 4, 16], [8, 16, 1, 4]]):
        for depth in depths:
            name = f'block-{block + 1}-depth-{depth}'
            output = args.output/f'{name}.json'
            with (args.output/f'{name}.log').open('w') as log:
                subprocess.run([sys.executable, str(Path(__file__).with_name('run_clean.py')), str(args.binary),
                                '--model', str(args.model), '--audio', str(args.audio), '--warmup', str(args.warmup),
                                '--encoder-batch', str(depth), '--runs', '1', '--output', str(output)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            report = json.loads(output.read_text())
            assert report['maximum_enqueued_encoder_layers'] == depth
            run = report['runs'][0]
            assert fingerprint(run) == fingerprint(reference), f'{name}: token/boundary mismatch'
            assert run['consumed_samples'] == reference['consumed_samples']
            results.append(dict(block=block + 1, depth=depth, seconds=run['seconds'],
                                tokens_and_boundaries_match=True, memory_bytes=report['memory_bytes'],
                                load_seconds=report['load_seconds'], thermal_start=report['thermal_start'], thermal_end=report['thermal_end']))
            summary = {str(d): statistics.median(r['seconds'] for r in results if r['depth'] == d)
                       for d in sorted({r['depth'] for r in results})}
            (args.output/'summary.json').write_text(json.dumps(dict(results=results, median_seconds=summary,
                reference=str(args.reference), scope='Three ordered blocks, fresh process and one 20-second warmup for every full-file measurement. Preparation/warmup excluded. Every token, chunk boundary and consumed sample count must match the validated reference.'), indent=2)+'\n')
            print(name, f"{run['seconds']:.6f}s", 'tokens/boundaries match', flush=True)


if __name__ == '__main__':
    main()
