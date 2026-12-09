"""Attribute Instruments ANE intervals to Core AI function invocations.

Export ODIEProfile, ane-hw-intervals, and metal-gpu-intervals tables with xctrace.
GPU tables can include other processes even when marked target-pid=SINGLE, so
filter them explicitly. Hardware interval coverage is evidence of execution,
not a claim about the undocumented arithmetic precision of individual kernels.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


def rows(path):
    root = ET.parse(path).getroot()
    ids = {element.get("id"): element for element in root.iter() if element.get("id")}
    fields = [column.findtext("mnemonic") for column in root.find(".//schema")]
    result = []
    for row in root.findall(".//row"):
        record = {}
        for key, element in zip(fields, row):
            element = ids[element.get("ref")] if element.get("ref") else element
            record[key] = int(element.text) if key in ("start", "duration", "time") else element.get("fmt", element.text or "")
        result.append(record)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--ane", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--process", default="granite-nar-coreai-bench")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    functions = [r for r in rows(args.operations) if r["event-id"] == "Function Execute"
                 and r["process"].startswith(args.process + " (")]
    predictions = [r for r in rows(args.ane) if r["event-label"] == "Neural Engine Prediction"]
    gpu = [r for r in rows(args.gpu) if r["process"].startswith(args.process + " (")]
    grouped = defaultdict(list)
    covered = 0
    for function in functions:
        start, end = function["start"], function["start"] + function["duration"]
        matched = [p for p in predictions if start <= p["start"] and p["start"] + p["duration"] <= end]
        covered += len(matched) == 1
        grouped[function["model-name"]].append(sum(p["duration"] for p in matched) / 1e6)
    report = dict(coreai_function_calls=len(functions), ane_predictions=len(predictions),
                  calls_with_one_contained_ane_prediction=covered,
                  gpu_intervals_for_target_process=len(gpu),
                  ane_prediction_total_ms=sum(p["duration"] for p in predictions) / 1e6,
                  coreai_function_total_ms=sum(f["duration"] for f in functions) / 1e6,
                  per_model={name: dict(calls=len(values), ane_median_ms=statistics.median(values),
                                         ane_total_ms=sum(values)) for name, values in grouped.items()},
                  interpretation=("ANE hardware predictions are matched to Core AI calls by temporal containment. GPU rows are filtered by process. Host frontend, token editing, copies, and collapse are outside these graph intervals."
                    if functions else "No matching Core AI execution events were captured. ANE activity and target-process GPU intervals are observable, but per-stage attribution is unavailable."))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
