"""Compare a native Qwen capture with its independent FP32 source fixture.

Inputs and raw reports contain private transcript data. Output is aggregate only.
The stage comparison includes per-position errors so large attention-sink
activations cannot hide errors across the rest of a sequence.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def errors(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    per_position = np.linalg.norm(a-b, axis=0) / np.maximum(np.linalg.norm(b, axis=0), 1e-12)
    return dict(relative_rms=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12)),
                maximum_absolute=float(np.max(np.abs(a-b))),
                median_position_relative_rms=float(np.median(per_position)),
                p95_position_relative_rms=float(np.quantile(per_position, .95)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    fixture = json.loads((a.fixture / "fixture.json").read_text())
    report = json.loads(a.report.read_text())
    result = report["runs"][-1]["result"]
    assert result["inputTokenIDs"] == fixture["input_ids"], "Tokenizer or audio-length mismatch"
    assert [w["text"] for w in result["words"]] == fixture["words"], "Word segmentation mismatch"
    classes = np.array(result["timestampClasses"])
    expected = np.array(fixture["timestamp_classes"])
    delta = np.abs(classes-expected)
    word_errors = [(actual["startSeconds"]-gold["start_time"], actual["endSeconds"]-gold["end_time"])
                   for actual, gold in zip(result["words"], fixture["word_timings"])]
    summary = dict(input_token_ids_exact=True, words=len(result["words"]),
        timestamp_class_exact_fraction=float((classes == expected).mean()),
        timestamp_class_difference_mean=float(delta.mean()), timestamp_class_difference_max=int(delta.max()),
        timestamp_class_within_one_fraction=float((delta <= 1).mean()),
        repaired_boundary_median_absolute_ms=np.median(np.abs(word_errors), axis=0).astype(float).tolist(),
        repaired_boundary_p95_absolute_ms=(np.quantile(np.abs(word_errors), .95, axis=0)*1000).tolist(),
        zero_duration_words=sum(w["startSeconds"] == w["endSeconds"] for w in result["words"]), stages={})
    summary["repaired_boundary_median_absolute_ms"] = [x*1000 for x in summary["repaired_boundary_median_absolute_ms"]]
    if a.capture:
        def source(name):
            spec = fixture["tensors"][name]
            return np.fromfile(a.fixture/spec["path"], dtype="float32").reshape(spec["shape"])
        names = {"features": "features", "audio_input": "audio-input", "audio_output": "audio-output",
                 "text_0_input": "text-0"}
        for stage in range(7):
            names["text_"+str(stage)+"_output"] = "text-"+str(4*(stage+1))
        for native, original in names.items():
            path = a.capture/(native+".f32")
            if not path.exists():
                continue
            expected = source(original)
            if native == "features": expected = expected[0]
            elif original.startswith("text-"): expected = expected[0].T
            else: expected = expected.T
            actual = np.fromfile(path, dtype="float32").reshape(expected.shape[0], -1)[:, :expected.shape[1]]
            summary["stages"][native] = errors(actual, expected)
    a.output.write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
