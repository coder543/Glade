"""Attribute Core AI hardware intervals to the measured Ming graph calls."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Granite"))
from analyze_trace import rows


def analyze(directory):
    process = "ming-tts-bench ("
    events = [
        e for e in rows(directory / "signposts.xml")
        if e["subsystem"] == "Glade" and e["category"] == "MingTTS"
        and e["process"].startswith(process)
    ]
    pending, scopes = {}, defaultdict(list)
    names = {"Flow sampler": "flow", "Audio aggregator": "aggregator"}
    for event in sorted(events, key=lambda e: e["time"]):
        identifier = event["identifier"]
        if event["event-type"] == "Begin":
            if identifier in pending:
                raise ValueError("Duplicate active Ming signpost")
            name = (event["message"] if event["name"] == "Transformer"
                    else names[event["name"]])
            pending[identifier] = name, event["time"]
        elif event["event-type"] == "End":
            if identifier not in pending:
                raise ValueError("Ming trace started in the middle of a graph call")
            name, start = pending.pop(identifier)
            scopes[name].append((start, event["time"]))
    if pending or not scopes:
        raise ValueError("Missing or incomplete Ming graph scopes")

    report = json.loads((directory / "benchmark.json").read_text())
    expected = Counter()
    for run in report["runs"]:
        expected.update(run["stage_calls"])
    # ISTFT and other host operations have timings but no Core AI signposts.
    expected = {name: count for name, count in expected.items()
                if name in {"flow", "aggregator"}
                or name.startswith(("language-", "codec-"))}
    if {name: len(values) for name, values in scopes.items()} != expected:
        raise ValueError("Trace graph counts do not match the measured runs")

    ane = [e for e in rows(directory / "ane.xml")
           if e["event-label"] == "Neural Engine Prediction"]
    gpu = [e for e in rows(directory / "gpu.xml")
           if e["process"].startswith(process)]
    stages = {}
    for name, intervals in scopes.items():
        counts = {"ane": [], "gpu": []}
        active = {"ane": [], "gpu": []}
        for start, end in intervals:
            for kind, hardware in [("ane", ane), ("gpu", gpu)]:
                matched = [e for e in hardware
                           if start <= e["start"]
                           and e["start"] + e["duration"] <= end]
                counts[kind].append(len(matched))
                active[kind].append(sum(e["duration"] for e in matched) / 1e6)
        durations = [(end - start) / 1e6 for start, end in intervals]
        stages[name] = {
            "calls": len(intervals),
            "graph_scope_total_ms": sum(durations),
            "median_graph_scope_ms": statistics.median(durations),
            **{f"{kind}_intervals": sum(counts[kind]) for kind in counts},
            **{f"{kind}_interval_counts_per_call": sorted(set(counts[kind]))
               for kind in counts},
            **{f"{kind}_interval_sum_ms": sum(active[kind]) for kind in active},
        }
    return {
        "stages": stages,
        "note": (
            "Hardware intervals are attributed by temporal containment. GPU "
            "intervals are also filtered by process. Interval sums can overlap "
            "and do not measure ALU occupancy or memory-bandwidth utilization. "
            "Use the separate untraced runs for throughput."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.directory)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
