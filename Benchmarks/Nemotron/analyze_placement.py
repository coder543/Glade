"""Match public stage signposts to hardware intervals in a short Instruments trace."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Granite"))
from analyze_trace import rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True,
                        help="Prefix of -signposts.xml, -ane.xml and -gpu.xml exports")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--process", default="nemotron-coreai-bench")
    parser.add_argument("--category", default="Nemotron")
    parser.add_argument("--name", help="Only this stage name, excluding enclosing recording scopes")
    parser.add_argument("--expected-predictions-per-stage", type=int, default=1)
    args = parser.parse_args()
    prefix = str(args.prefix)
    process = args.process + " ("
    pending, intervals = {}, []
    events = rows(prefix + "-signposts.xml")
    events = list({(r["process"], r["identifier"], r["time"], r["event-type"]): r for r in events}.values())
    for event in sorted(events, key=lambda r: r["time"]):
        if (event["subsystem"] != "STTCoreAI" or event["category"] != args.category
                or not event["process"].startswith(process)
                or (args.name is not None and event["name"] != args.name)):
            continue
        key = event["name"], event["identifier"]
        if event["event-type"] == "Begin":
            assert key not in pending
            pending[key] = event["time"]
        elif event["event-type"] == "End":
            intervals.append((event["name"], pending.pop(key), event["time"]))
    assert not pending, "Incomplete stage intervals"
    predictions = [row for row in rows(prefix + "-ane.xml")
                   if row["event-label"] == "Neural Engine Prediction"]
    stages = defaultdict(list)
    matched_ids, covered, expected_covered = set(), 0, 0
    for name, start, end in intervals:
        matched = [(i, row) for i, row in enumerate(predictions)
                   if start <= row["start"] and row["start"] + row["duration"] <= end]
        covered += len(matched) == 1
        expected_covered += len(matched) == args.expected_predictions_per_stage
        matched_ids.update(i for i, _ in matched)
        stages[name].append(((end - start) / 1e6,
                             sum(row["duration"] for _, row in matched) / 1e6))
    report = dict(
        stage_intervals=len(intervals), stages_with_one_ane_prediction=covered,
        expected_predictions_per_stage=args.expected_predictions_per_stage,
        stages_with_expected_ane_predictions=expected_covered,
        unique_ane_predictions=len(matched_ids),
        gpu_intervals_for_target=sum(row["process"].startswith(process)
                                     for row in rows(prefix + "-gpu.xml")),
        stages={name: dict(calls=len(values),
                          median_call_ms=statistics.median(v[0] for v in values),
                          median_ane_ms=statistics.median(v[1] for v in values),
                          total_call_ms=sum(v[0] for v in values),
                          total_ane_ms=sum(v[1] for v in values))
                for name, values in stages.items()},
        note="Stage attribution by temporal containment; hardware intervals do not measure ALU occupancy.")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
