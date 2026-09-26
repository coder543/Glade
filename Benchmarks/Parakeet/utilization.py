"""Useful arithmetic per encoder wall-second, excluding padded positions.

This is a peak-reference efficiency estimate, not a hardware occupancy counter.
Two operations per multiply-accumulate. Relative-position keys are precomputed
at export, and unselected relative logits are not useful mathematical work.
"""
import argparse
import json
import statistics
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('report', type=Path)
p.add_argument('--peak-tflops', type=float, default=18.6)
a = p.parse_args()
x = json.loads(a.report.read_text())
if x.get('encoder_concurrency', 1) != 1:
    raise SystemExit('Concurrent encoder intervals overlap. Use traced union time, not summed stage durations, for efficiency.')
width, layers = 1024, 24
# Two feed-forwards; Q/K/V/output; GLU up + down; depthwise kernel; final joint projection.
parameters = layers*(4*width*4096+7*width*width+9*width)+width*640
lengths = [(c['sample_count']//160+7)//8 for c in x['chunks']]
useful = 2*sum(lengths)*parameters + 6*layers*width*sum(n*n for n in lengths)
seconds = statistics.median(sum(r['stage_seconds']['encoder']) for r in x['runs'])
padded = sum(next(b for b in x['frame_buckets'] if 8*b >= c['sample_count']//160+1) for c in x['chunks'])
print(json.dumps(dict(valid_encoder_positions=sum(lengths), padded_capacity_positions=padded,
    useful_encoder_operations=useful, median_encoder_seconds=seconds,
    useful_tflops_per_second=useful/1e12/seconds,
    provisional_peak_tflops=a.peak_tflops, peak_reference_efficiency=useful/1e12/seconds/a.peak_tflops,
    excludes=['padding', 'export-time positional projections', 'discarded relative-logit columns',
              'extra arithmetic introduced by equivalent graph reauthoring',
              'CPU decoder', 'subsampling graph', 'normalization and other non-MAC operations'],
    limitation='Stage wall time includes dispatch and transfers. Requires verified execution placement. Not measured ALU occupancy.'), indent=2))
