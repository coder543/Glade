"""Attribute hardware intervals to Tiny's leaf graph and language scopes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Granite"))
from analyze_trace import rows


def collect_scopes(events, process):
    pending, scopes = {}, defaultdict(list)
    categories = {"MingTinyAudio", "MingTinyLanguage"}
    for event in sorted(events, key=lambda row: row["time"]):
        if (event.get("subsystem") != "Glade" or event.get("category") not in categories
                or not event.get("process", "").startswith(process + " (")):
            continue
        if event["event-type"] not in ("Begin", "End"):
            continue
        key = event["process"], event["category"], event["identifier"]
        if event["event-type"] == "Begin":
            if key in pending:
                raise ValueError("Duplicate active Tiny signpost")
            if event["category"] == "MingTinyLanguage" and event["name"] in ("Prefill", "Decode"):
                stage = "language/" + event["name"].lower()
            elif event["category"] == "MingTinyAudio" and event["name"] == "Audio graph":
                stage = "audio/" + event["message"]
            elif event["category"] == "MingTinyAudio" and event["name"] == "Flow sampler":
                stage = "flow_sampler"
            else:
                raise ValueError("Unexpected Tiny signpost scope")
            pending[key] = stage, event["name"], event["time"]
        else:
            if key not in pending:
                raise ValueError("Tiny trace begins in the middle of a scope")
            stage, name, start = pending.pop(key)
            if name != event["name"] or event["time"] < start:
                raise ValueError("Mismatched Tiny signpost end")
            scopes[stage].append((start, event["time"]))
    if pending or not scopes:
        raise ValueError("Missing or incomplete Tiny scopes")
    return dict(scopes)


def validate_counts(scopes, report):
    # Reference aggregation invokes one graph per prompt latent, while its
    # current timing counter wraps the complete reference. Do not infer that
    # graph count from a filename or silently undercount it.
    if report.get("reference_audio"):
        raise ValueError("Reference-conditioned traces need a recorded reference latent count")
    recorded = Counter()
    for run in report["runs"]:
        for name, count in run["stage_calls"].items():
            if type(count) is not int or count < 0:
                raise ValueError("Invalid Tiny stage count")
            recorded[name] += count
    expected = {}
    for name, count in recorded.items():
        if name.startswith("prepare/") or name == "istft":
            continue
        if name == "flow":
            expected["flow_sampler"] = count
            expected["audio/flow"] = count * 10
        elif name in ("language/prefill", "language/decode"):
            expected[name] = count
        elif name in ("aggregator", "codec-0", "codec-1"):
            expected["audio/" + name] = count
        else:
            raise ValueError("Unexpected timed Tiny stage: " + name)
    expected = {name: count for name, count in expected.items() if count}
    if not expected.get("flow_sampler") or {name: len(values) for name, values in scopes.items()} != expected:
        raise ValueError("Trace graph counts do not match measured runs")
    outer = scopes.get("flow_sampler", [])
    inner = scopes.get("audio/flow", [])
    for start, end in outer:
        if sum(start <= a and b <= end for a, b in inner) != 10:
            raise ValueError("Each flow sampler must contain ten flow graph calls")
    if any(sum(start <= a and b <= end for start, end in outer) != 1 for a, b in inner):
        raise ValueError("Flow graph is not contained in exactly one sampler")


def analyze_events(events, ane, gpu, report, process="ming-tiny-bench"):
    scopes = collect_scopes(events, process)
    validate_counts(scopes, report)
    # Only leaf scopes receive hardware intervals. The flow sampler encloses
    # ten audio/flow calls and is reported separately, never counted twice.
    leaves = sorted((start, end, name) for name, intervals in scopes.items()
                    if name != "flow_sampler" for start, end in intervals)
    if any(left[1] > right[0] for left, right in zip(leaves, leaves[1:])):
        raise ValueError("Overlapping Tiny leaf scopes cannot be uniquely attributed")
    hardware = {
        "ane": [row for row in ane if row["event-label"] == "Neural Engine Prediction"],
        "gpu": [row for row in gpu if row["process"].startswith(process + " (")],
    }
    counts = {kind: defaultdict(list) for kind in hardware}
    durations = {kind: defaultdict(list) for kind in hardware}
    assigned = {kind: set() for kind in hardware}
    for start, end, name in leaves:
        for kind, intervals in hardware.items():
            matches = [(index, row) for index, row in enumerate(intervals)
                       if row["duration"] > 0 and start <= row["start"]
                       and row["start"] + row["duration"] <= end]
            counts[kind][name].append(len(matches))
            durations[kind][name].append(sum(row["duration"] for _, row in matches) / 1e6)
            assigned[kind].update(index for index, _ in matches)
    stages = {}
    for name, intervals in scopes.items():
        if name == "flow_sampler":
            continue
        elapsed = [(end - start) / 1e6 for start, end in intervals]
        stages[name] = dict(
            calls=len(intervals), scope_total_ms=sum(elapsed), median_scope_ms=statistics.median(elapsed),
            **{kind + "_intervals": sum(counts[kind][name]) for kind in hardware},
            **{kind + "_interval_counts_per_call": sorted(set(counts[kind][name])) for kind in hardware},
            **{kind + "_interval_sum_ms": sum(durations[kind][name]) for kind in hardware})
    flow = [(end - start) / 1e6 for start, end in scopes.get("flow_sampler", [])]
    return dict(
        stages=stages,
        containers={"flow_sampler": dict(calls=len(flow), scope_total_ms=sum(flow),
                    median_scope_ms=statistics.median(flow), graph_calls_per_sampler=10)},
        hardware={kind: dict(captured_intervals=len(intervals), attributed_intervals=len(assigned[kind]),
                             unattributed_intervals=len(intervals) - len(assigned[kind]))
                  for kind, intervals in hardware.items()},
        note="Hardware intervals are attributed by full temporal containment in disjoint leaf scopes; GPU intervals also match the process. ANE events have no process attribution here. The outer flow sampler includes its ten graph scopes and is not additive. Hardware intervals may overlap each other: their duration sums are not occupancy or bandwidth utilization. Untraced runs provide throughput.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze_events(rows(args.directory / "signposts.xml"), rows(args.directory / "ane.xml"),
                            rows(args.directory / "gpu.xml"),
                            json.loads((args.directory / "benchmark.json").read_text()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
