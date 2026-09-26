"""Summarize current public VM/rusage counters from MemoryLog.swift JSONL.

Stage names are inferred from consecutive completion checkpoints. Samples are
not exact peaks; OS lifetime peaks include preparation and warmup. Do not sum
client and neural attribution or compare them directly across operating systems.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    stages = defaultdict(list)
    chunks = []
    chunk = None
    for index, row in enumerate(rows):
        event = row['event']
        if event.startswith('chunk.') and event.endswith('.begin'):
            chunk = dict(samples=int(event.split('.')[1]), start_index=index, checkpoints={})
        elif chunk is not None and event in ['features.end', 'encoder.end', 'ctc.end',
                                            'projector.end', 'editor.end', 'head.end']:
            start = chunk.get('previous_index', chunk['start_index'])
            section = rows[start:index+1]
            stages[event[:-4]].extend(section)
            chunk['checkpoints'][event] = row
            chunk['previous_index'] = index
        elif event == 'chunk.end' and chunk is not None:
            section = rows[chunk['start_index']:index+1]
            chunk['peak_bytes'] = maxima(section)
            del chunk['start_index']
            chunk.pop('previous_index', None)
            chunks.append(chunk)
            chunk = None
    return dict(log=str(path), checkpoints=[r for r in rows if r['event'] != 'sample'],
                sampled_peak_bytes=maxima(rows),
                sampled_peak_by_stage={k: maxima(v) for k, v in stages.items()}, chunks=chunks,
                scope=__doc__.strip())


def maxima(rows):
    return {k: max(r['bytes'].get(k, 0) for r in rows) for k in rows[0]['bytes']} if rows else {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    reports = [summarize(path) for path in args.logs]
    args.output.write_text(json.dumps(reports, indent=2)+'\n')
    for report in reports:
        print(report['log'])
        for row in report['checkpoints']:
            if not row['event'].startswith('prepare.'):
                b = row['bytes']
                print(row['event'], 'client MB', round(b['client_footprint']/1e6, 2),
                      'neural MB', round(b['rusage_neural_footprint']/1e6, 2))


if __name__ == '__main__':
    main()
