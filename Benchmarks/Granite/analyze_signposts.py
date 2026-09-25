"""Match public runtime signpost scopes to measured ANE/GPU activity."""
import argparse
from collections import defaultdict
from pathlib import Path
from analyze_trace import rows
import json

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signposts", type=Path, required=True)
    p.add_argument("--ane", type=Path, required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    events = [r for r in rows(args.signposts) if r["subsystem"] == "Lexeme.GraniteCoreAI" and r["name"] in ("Granite tile", "Granite recording")]
    # Adding os_signpost to Core AI can expose the same event through multiple
    # table projections. Count a process/identifier/timestamp event only once.
    events = list({(r["process"], r["identifier"], r["time"], r["event-type"]): r for r in events}.values())
    events.sort(key=lambda r: r["time"])
    begins, intervals = {}, []
    for event in events:
        key = event["process"], event["identifier"], event["name"]
        if event["event-type"] == "Begin":
            begins[key] = event
        elif event["event-type"] == "End":
            begin = begins.pop(key, None)
            if begin is None: continue
            intervals.append(dict(name=event["name"], stage=begin["message"], start=begin["time"], end=event["time"], process=event["process"]))
    recordings = [r for r in intervals if r["name"] == "Granite recording"]
    scope = max(recordings, key=lambda r: r["end"] - r["start"]) if recordings else None
    def selected(r):
        return scope is None or scope["start"] <= r["start"] and r["end"] <= scope["end"]
    intervals = [r for r in intervals if r["name"] == "Granite tile" and selected(r)]
    assert scope is None or not any(scope["start"] <= r["time"] <= scope["end"] for r in begins.values()), "Unclosed intervals within recording"
    def hardware_selected(r):
        return selected(dict(start=r["start"], end=r["start"] + r["duration"]))
    ane = [r for r in rows(args.ane) if r["event-label"] == "Neural Engine Prediction" and hardware_selected(r)]
    gpu = [r for r in rows(args.gpu) if r["process"].startswith("granite-tiled-native (") and hardware_selected(r)]
    grouped = defaultdict(lambda: dict(calls=0, calls_with_ane=0, ane_predictions=0, gpu_intervals=0,
                                     interval_ms=0, ane_ms=0, gpu_ms=0))
    for interval in intervals:
        def inside(row):
            return interval["start"] <= row["start"] and row["start"] + row["duration"] <= interval["end"]
        predictions = [r for r in ane if inside(r)]
        kernels = [r for r in gpu if inside(r)]
        record = grouped[interval["stage"]]
        record["calls"] += 1
        record["calls_with_ane"] += bool(predictions)
        record["ane_predictions"] += len(predictions)
        record["gpu_intervals"] += len(kernels)
        record["interval_ms"] += (interval["end"] - interval["start"]) / 1e6
        record["ane_ms"] += sum(r["duration"] for r in predictions) / 1e6
        record["gpu_ms"] += sum(r["duration"] for r in kernels) / 1e6
    assert sum(r["ane_predictions"] for r in grouped.values()) <= len(ane)
    assert sum(r["gpu_intervals"] for r in grouped.values()) <= len(gpu)
    report = dict(calls=len(intervals), ane_predictions=len(ane), target_gpu_intervals=len(gpu),
        per_stage=dict(grouped),
        note="Public runtime signpost scopes matched by temporal containment. These fixed tile graphs are reused at longer input lengths. GPU/ANE interval sums are not utilization or whole-system energy measurements.")
    def union_ns(spans):
        total, end = 0, -1
        for a, b in sorted(spans):
            total += max(0, b - max(a, end)); end = max(end, b)
        return total
    report["recording"] = scope
    report["graph_seconds"] = union_ns((r["start"], r["end"]) for r in intervals) / 1e9
    report["ane_prediction_seconds"] = union_ns((r["start"], r["start"] + r["duration"]) for r in ane) / 1e9
    if scope:
        report["wall_seconds"] = (scope["end"] - scope["start"]) / 1e9
        report["outside_graph_seconds"] = report["wall_seconds"] - report["graph_seconds"]
        report["prediction_interval_coverage"] = report["ane_prediction_seconds"] / report["wall_seconds"]
    save_json(args.output, report)
    for name, record in grouped.items():
        print(name, record)


if __name__ == "__main__":
    main()
