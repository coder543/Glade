"""Compare native probabilities with the independent FP32 source (not DER)."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(actual, expected):
    assert actual.shape == expected.shape and actual.ndim == 2 and actual.shape[1] == 8
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    native_active, source_active = actual > 0.5, expected > 0.5
    union = np.count_nonzero(native_active | source_active)
    return dict(frames=len(actual), probability_mae=float(np.abs(actual-expected).mean()),
                probability_max_error=float(np.abs(actual-expected).max(initial=0)),
                active_union_disagreement=float(np.count_nonzero(native_active != source_active)/max(1, union)),
                source_active_frames=source_active.sum(0).tolist(),
                native_active_frames=native_active.sum(0).tolist(),
                note="Arrival-order slots are compared directly at threshold 0.5; not annotated DER.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(np.fromfile(args.native, dtype='<f4').reshape(-1, 8),
                     np.fromfile(args.source, dtype='<f4').reshape(-1, 8))
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
