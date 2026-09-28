"""Evaluate a controlled speaker-turn fixture without publishing its identity.

The private reference JSON contains `turns` with speaker (integer), start and end
in seconds. Input probabilities are time-major little-endian FP32, eight slots
per 10-ms frame. Uses one recording-wide optimal slot permutation. This diagnostic
is not DER: boundaries are scored only on overlapping, correctly mapped activity,
with unmatched boundaries reported separately. It must not be used to hide misses,
speaker confusion or fragmentation behind a small conditional timing error.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from score_timestamps import boundary_metrics


def segments(active):
    edges = np.diff(np.r_[False, active, False].astype(int))
    return [(a * .01, b * .01) for a, b in
            zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def score(turns, probabilities, minimum_seconds=0):
    assert probabilities.ndim == 2 and probabilities.shape[1] == 8
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    speakers = sorted({t['speaker'] for t in turns})
    assert 0 < len(speakers) <= 8
    times = np.arange(len(probabilities)) * .01
    gold = np.zeros((len(times), len(speakers)), dtype=bool)
    for turn in turns:
        assert 0 <= turn['start'] < turn['end']
        gold[(times >= turn['start']) & (times < turn['end']), speakers.index(turn['speaker'])] = True
    active = probabilities > .5
    overlap = gold.astype(float).T @ active.astype(float)
    rows, columns = linear_sum_assignment(-overlap)
    mapping = {speakers[r]: int(c) for r, c in zip(rows, columns)}
    predicted = [[(a, b) for a, b in segments(active[:, slot]) if b - a >= minimum_seconds - 1e-9]
                 for slot in range(8)]
    starts, ends = [], []
    for turn in turns:
        candidates = [(a, b) for a, b in predicted[mapping[turn['speaker']]]
                      if a < turn['end'] and b > turn['start']]
        if not candidates:
            continue
        start = min((a for a, _ in candidates), key=lambda a: abs(a - turn['start']))
        end = min((b for _, b in candidates), key=lambda b: abs(b - turn['end']))
        if abs(start - turn['start']) <= .75:
            starts.append(start - turn['start'])
        if abs(end - turn['end']) <= .75:
            ends.append(end - turn['end'])
    return {
        'reference_turns': len(turns), 'reference_speakers': len(speakers),
        'predicted_segments': sum(map(len, predicted)),
        'probability_threshold': .5, 'minimum_segment_seconds': minimum_seconds,
        'matching_tolerance_seconds': .75,
        'matched_starts': len(starts), 'matched_ends': len(ends),
        'unmatched_boundaries': 2 * len(turns) - len(starts) - len(ends),
        'start': boundary_metrics(starts), 'end': boundary_metrics(ends),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--probabilities', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    turns = json.loads(args.reference.read_text())['turns']
    probabilities = np.fromfile(args.probabilities, dtype='<f4').reshape(-1, 8)
    result = {'raw': score(turns, probabilities),
              'lexeme_minimum_200_ms': score(turns, probabilities, minimum_seconds=.2)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
