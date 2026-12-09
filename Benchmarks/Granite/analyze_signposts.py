"""Match public runtime signpost scopes to measured ANE/GPU activity."""
import argparse
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter
from analyze_trace import rows
import json

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def recording_scope(recordings, index=None):
    measured = sorted((row for row in recordings if row['stage'] != 'Warmup'), key=lambda row: row['start'])
    assert not recordings or measured, 'Trace captured warmup but no measured recording'
    if index is not None:
        if not 0 <= index < len(measured):
            raise ValueError('Measured recording index is out of range')
        return measured[index]
    return max(measured, key=lambda row: row['end'] - row['start']) if measured else None


def cpu_samples(path, scope):
    root = ET.parse(path).getroot()
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    def resolve(e): return ids[e.get("ref")] if e.get("ref") else e
    fields = [c.findtext("mnemonic") for c in root.find(".//schema")]
    leaf, inclusive = Counter(), Counter()
    for row in root.findall(".//row"):
        values = {k: resolve(v) for k, v in zip(fields, row)}
        if values["process"].get("fmt", "") != scope["process"]: continue
        if not scope["start"] <= int(values["time"].text) <= scope["end"]: continue
        if values["thread-state"].get("fmt") != "Running": continue
        names = [resolve(f).get("name", "") for f in values["stack"] if f.tag == "frame"]
        weight = int(values["weight"].text) / 1e9
        if names: leaf[names[0]] += weight
        for name in set(names):
            if any(t in name for t in ["STTTileTensor", "STTAttentionMerger", "STTTiledTranscriber", "STTFeatures"]):
                inclusive[name] += weight
    return dict(leaf_sample_seconds=leaf.most_common(20), inclusive_sample_seconds=inclusive.most_common(20),
                note="Running-thread time-profile samples within the recording scope. Inclusive entries overlap; these are not disjoint wall times or hardware bandwidth counters.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signposts", type=Path, required=True)
    p.add_argument("--ane", type=Path, required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu", type=Path, help="Symbolicated time-profile table")
    p.add_argument("--process-name", default="granite-tiled-native")
    p.add_argument("--recording-index", type=int, help="Zero-based measured recording, excluding warmup; default selects the longest")
    args = p.parse_args()
    events = [r for r in rows(args.signposts) if r["process"].startswith(args.process_name + " (") and r["subsystem"] in ("Glade.STTCoreAI", "Lexeme.STTCoreAI", "Glade") and r["name"] in ("GraniteNAR tile", "STT tile", "GraniteNAR encoder stream", "STT encoder stream", "GraniteNAR editor stream", "STT editor stream", "GraniteNAR shape loading", "STT shape loading", "GraniteNAR stage", "STT stage", "Granite recording", "STT recording", "GraniteNAR recording", "Silero VAD", "Calibration graph", "TurboCTC stage", "TurboCTC frontend", "Parakeet encoder", "Parakeet TDT encoder", "Parakeet decoder", "Parakeet 110M encoder", "Parakeet 110M decoder", "Cohere encoder", "Cohere decoder", "Nemotron subsampling", "Nemotron encoder", "Nemotron preview encoder", "Nemotron decoder step", "Nemotron decoder joint", "Diarization update", "Stateful recording", "Qwen graph", "Qwen ASR graph", "Qwen recording")]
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
            intervals.append(dict(name=event["name"], stage=begin["message"] or begin["name"], start=begin["time"], end=event["time"], process=event["process"]))
    recordings = [r for r in intervals if r["name"] in ("Granite recording", "STT recording", "GraniteNAR recording", "Stateful recording", "Qwen recording")]
    scope = recording_scope(recordings, args.recording_index)
    def selected(r):
        return scope is None or scope["start"] <= r["start"] and r["end"] <= scope["end"]
    shape_loads = [r for r in intervals if r["name"] in ("GraniteNAR shape loading", "STT shape loading") and selected(r)]
    frontend_intervals = [r for r in intervals if r["name"] == "TurboCTC frontend" and selected(r)]
    intervals = [r for r in intervals if r["name"] in ("GraniteNAR tile", "STT tile", "GraniteNAR encoder stream", "STT encoder stream", "GraniteNAR editor stream", "STT editor stream", "GraniteNAR stage", "STT stage", "Silero VAD", "Calibration graph", "TurboCTC stage", "Parakeet encoder", "Parakeet TDT encoder", "Parakeet decoder", "Parakeet 110M encoder", "Parakeet 110M decoder", "Cohere encoder", "Cohere decoder", "Nemotron subsampling", "Nemotron encoder", "Nemotron preview encoder", "Nemotron decoder step", "Nemotron decoder joint", "Diarization update", "Qwen graph", "Qwen ASR graph") and selected(r)]
    assert scope is None or not any(scope["start"] <= r["time"] <= scope["end"] for r in begins.values()), "Unclosed intervals within recording"
    def hardware_selected(r):
        return selected(dict(start=r["start"], end=r["start"] + r["duration"]))
    # Core AI uses the generic prediction label; Core ML includes its compiled
    # graph name. Loading/compilation events must not count as inference.
    ane = [r for r in rows(args.ane)
           if (r["event-label"] == "Neural Engine Prediction"
               or r["event-label"].endswith("_AneInference Prediction"))
           and hardware_selected(r)]
    gpu = [r for r in rows(args.gpu) if r["process"].startswith(args.process_name + " (") and hardware_selected(r)]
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
    def enclosing_count(row):
        return sum(i["start"] <= row["start"] and row["start"] + row["duration"] <= i["end"] for i in intervals)
    report = dict(calls=len(intervals), ane_predictions=len(ane), target_gpu_intervals=len(gpu),
        per_stage=dict(grouped),
        ambiguous_ane_intervals=sum(enclosing_count(r) > 1 for r in ane),
        ambiguous_gpu_intervals=sum(enclosing_count(r) > 1 for r in gpu),
        note="Public runtime scopes matched by temporal containment. Concurrent calls can enclose the same hardware event; their per-stage counts are not additive or definitive ownership attribution. Union coverage below counts each interval once. GPU/ANE intervals are not arithmetic utilization, bandwidth or energy measurements.")
    def union_ns(spans):
        total, end = 0, -1
        for a, b in sorted(spans):
            total += max(0, b - max(a, end)); end = max(end, b)
        return total
    report["recording"] = scope
    report["shape_loading_seconds"] = union_ns((r["start"], r["end"]) for r in shape_loads) / 1e9
    report["shape_loads"] = shape_loads
    report["graph_seconds"] = union_ns((r["start"], r["end"]) for r in intervals) / 1e9
    report["frontend_calls"] = len(frontend_intervals)
    report["frontend_seconds"] = union_ns((r["start"], r["end"]) for r in frontend_intervals) / 1e9
    report["ane_prediction_seconds"] = union_ns((r["start"], r["start"] + r["duration"]) for r in ane) / 1e9
    report["target_gpu_seconds"] = union_ns((r["start"], r["start"] + r["duration"]) for r in gpu) / 1e9
    combined = union_ns([(r["start"], r["start"] + r["duration"]) for r in ane + gpu]) / 1e9
    report["ane_gpu_overlap_seconds"] = report["ane_prediction_seconds"] + report["target_gpu_seconds"] - combined
    if scope:
        report["wall_seconds"] = (scope["end"] - scope["start"]) / 1e9
        report["outside_graph_seconds"] = report["wall_seconds"] - report["graph_seconds"]
        report["outside_frontend_and_graph_seconds"] = report["wall_seconds"] - union_ns(
            (r["start"], r["end"]) for r in intervals + frontend_intervals) / 1e9
        report["prediction_interval_coverage"] = report["ane_prediction_seconds"] / report["wall_seconds"]
        if args.cpu: report["cpu_samples"] = cpu_samples(args.cpu, scope)
    save_json(args.output, report)
    for name, record in grouped.items():
        print(name, record)


if __name__ == "__main__":
    main()
