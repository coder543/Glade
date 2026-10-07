"""Consolidate the explicit Mac FluidAudio/Phonon experiment, without inference."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as ET

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Granite"))
from analyze_trace import rows
from evaluate import word_errors


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence
    normalize = EnglishTextNormalizer({})
    reports = {}
    names = ("fluid-default-full", "fluid-no-repair-full", "coreai-lut6-full",
             "fluid-default-short", "coreai-lut6-short", "coreai-fixed15-full",
             "fluid-fixed15-full", "fluid-no-repair-profile")
    for name in names:
        path = root / (name + ".json")
        data = json.loads(path.read_text())
        runs = [r for r in data["runs"] if not r.get("warmup", False)]
        reference_path = args.references / ("jfk_rice_16k_20s.txt" if name.endswith("short") else "jfk_rice_16k.txt")
        reference = normalize(reference_path.read_text()).split()
        errors = word_errors(reference, normalize(runs[0]["text"]).split())
        assert all(r["text"] == runs[0]["text"] for r in runs)
        times = [r.get("seconds", r.get("inference_seconds")) for r in runs]
        duration = data.get("audio_seconds", runs[0].get("audio_seconds"))
        record = dict(raw_report=path.name, raw_sha256=digest(path),
                      seconds=times, median_seconds=statistics.median(times),
                      audio_seconds=duration, rtfx=duration/statistics.median(times),
                      word_errors=errors, reference_words=len(reference), wer=errors/len(reference),
                      stable_transcript=True,
                      thermal_states=[[r["thermal_start"], r["thermal_end"]] for r in runs],
                      peak_attributed_bytes=max(r["sampled_peak_bytes"]["client_plus_accelerator_nofootprint"] for r in runs),
                      preparation_seconds=data.get("load_seconds", data.get("preparation_seconds")))
        if data.get("chunks"):
            end = 0
            for chunk in data["chunks"]:
                assert chunk["start_sample"] == end
                end += chunk["sample_count"]
            assert abs(end/16000-duration) < 1e-6
            record.update(chunks=len(data["chunks"]), complete_contiguous_samples=end)
        if "token_ids" in runs[0]:
            assert all(r["token_ids"] == runs[0]["token_ids"] for r in runs)
            for run in runs:
                for field in ("word_timings", "token_timings"):
                    previous = -1.0
                    assert len(run[field]) == len(data["chunks"])
                    for chunk, timings in zip(data["chunks"], run[field]):
                        for timing in timings:
                            start, stop = timing["startSeconds"], timing["endSeconds"]
                            assert math.isfinite(start) and math.isfinite(stop)
                            assert 0 <= start <= stop <= chunk["sample_count"]/16000+1e-6
                            absolute = chunk["start_sample"]/16000+start
                            assert absolute+1e-6 >= previous
                            previous = absolute
            record["batch_vs_scalar_token_differences"] = runs[0]["different_from_separate_decoding_chunks"]
            record["scalar_reference_word_errors"] = word_errors(reference, normalize(data["separate_decoding_text"]).split())
            record["native_timings_finite_ordered_in_chunk_bounds"] = True
        if runs[0].get("decoder_prediction_profile"):
            record["decoder_prediction_profile"] = runs[0]["decoder_prediction_profile"]
        reports[name] = record

    functions = [r for r in rows(root/"coreai-ODIEProfile.xml") if r["event-id"] == "Function Execute"
                 and r["process"].startswith("parakeet-coreai-bench (")]
    grouped = defaultdict(list)
    for row in sorted(functions, key=lambda r:r["start"]):
        grouped[row["model-name"]].append(row)
    chunk_count = reports["coreai-lut6-full"]["chunks"]
    encoder = []
    for name, values in grouped.items():
        if name == "subsampling" or name.startswith("encoder_"):
            assert len(values) == 2*chunk_count
            encoder += values[chunk_count:]
    # The harness completes all independent scalar reference calls before the
    # timed batch. The latter repeats each encoder once per chunk, then executes
    # only decoder_batch. A whole-trace GPU count conflates those two phases.
    batch = grouped["decoder_batch"]
    start = min(r["start"] for r in encoder)
    stop = max(r["start"]+r["duration"] for r in encoder+batch)
    ane = [r for r in rows(root/"coreai-ane-hw-intervals.xml") if r["event-label"] == "Neural Engine Prediction"]
    gpu = [r for r in rows(root/"coreai-metal-gpu-intervals.xml") if r["process"].startswith("parakeet-coreai-bench (")]
    timed_ane = [r for r in ane if start <= r["start"] and r["start"]+r["duration"] <= stop]
    timed_gpu = [r for r in gpu if r["start"] < stop and r["start"]+r["duration"] > start]
    assert len(timed_ane) == len(encoder)+len(batch) and not timed_gpu
    fluid_ane = [r for r in rows(root/"fluid-ane-hw-intervals.xml") if r.get("event-depth") == "0"
                 and r["event-label"].startswith("Encoder_") and r["event-label"].endswith(" Prediction")]
    fluid_gpu = [r for r in rows(root/"fluid-metal-gpu-intervals.xml") if r["process"].startswith("FluidPhononReference (")]
    assert len(fluid_ane) == 4 and not fluid_gpu
    coreai_target = ET.parse(root/"coreai-placement-toc.xml").find(".//target/process")
    assert coreai_target.get("return-exit-status") == "0"

    here = Path(__file__).resolve().parent
    publisher = json.loads((here/"m3-2026-09-30-fermion-cli.json").read_text())
    memory = json.loads((here/"m3-2026-09-30-memory.json").read_text())
    sizes = json.loads((here/"publication-2026-09-30.json").read_text())["archives"]
    report = dict(date="2026-10-07", hardware="M3 MacBook Air, 16 GB", os="macOS 27.0.1 (26A434)",
        audio="JFK's We choose to go to the Moon speech", measured=reports,
        method=dict(build="Release", runs=3, warmup="One full same-configuration pass; Core AI additionally validates each independent chunk",
          timing="Loading excluded. FluidAudio file API includes I/O and internal chunk handling; Core AI preloads PCM and reports planning separately. Fixed-cut controls both preload PCM. Profiling run has one measured pass and is not a headline time.",
          wer="Whisper EnglishTextNormalizer({}); word Levenshtein; one recording, not a corpus-level accuracy ranking",
          memory="Public task_vm_info every 20 ms; physical footprint plus simultaneous neural/graphics no-footprint ledgers. Includes cache accounting and compression; excludes unattributed driver/system memory. This is attribution, not proved physical residency.",
          loading="First observed loads, not a controlled cold-cache comparison; no global cache deletion",
          no_fluidaudio_source_modifications=True),
        reference_sha256={p.name:digest(p) for p in args.references.glob("jfk_rice_16k*.txt")},
        fluid_source_revision="ea63ac36fcadb8a6611d0f58a8e4a0e7dd4381e2",
        executable_provenance=dict(
          coreai=dict(sha256="953d4b220ef9004730f073ab65f2bdeef336e7d0eca50621f01e1e06b3dd8a20", note="Existing October 1 Release parakeet-coreai-bench binary"),
          fluid=dict(sha256="3461f2d10493147a872938da2f9becc7de137745ace76a3e403589c0e13e978b", note="Fresh Release build of FluidPhononReference")),
        source_weights=dict(repository="FermionResearch/Phonon-2",revision="9c7fef3584499a88fe8d394427f45851bbb8b446"),
        manifests=json.loads((root/"verified-manifests.json").read_text()),
        size=dict(fluid_required_payload_bytes=357573278, fluid_payload_with_notices_readme_config_bytes=357602938,
          fluid_lzfse_archive_bytes=256770388, fluid_lzraven_archive_bytes=210645488,
          archive_note="Local lossless packaging experiment, not a published FluidAudio download. Every LZRAVEN-extracted file verified against its original SHA256; 4 MiB blocks, two threads, no xattrs/owner/time/ACL metadata.",
          fluid_smallest_encoder_required_payload_bytes=212694539,
          coreai_published_archives=sizes, original_publisher_download_bytes=163515201),
        placement=dict(coreai_timed=dict(encoder_calls=len(encoder),decoder_batch_calls=len(batch),ane_predictions=len(timed_ane),gpu_intervals=len(timed_gpu)),
          coreai_warmup=dict(scalar_decoder_calls=len(grouped["decoder"]),gpu_intervals=len(gpu),note="Independent reference warmup uses the scalar GPU fallback. It is excluded from timed batched inference."),
          fluid_short=dict(encoder_ane_predictions=len(fluid_ane),gpu_intervals=len(fluid_gpu),
            note="Four outer Encoder prediction intervals across warmup and measurement. Core ML model-activity table was empty; graph attribution uses the named ANE intervals and public compute plan. xctrace reached its 20-second limit after result/cleanup and killed the still-existing target. Untraced benchmarks all exited normally."),
          fluid_estimated_compute_plan=json.loads((root/"fluid-compute-plan.json").read_text()),
          coreai_cache_heuristic_note="The benchmark's cache inspection was unknown for encoder/batched assets and classified scalar decoder as no ANE. Runtime placement conclusions use the independent trace, not that heuristic."),
        historical_publisher=dict(date="2026-09-30",cli_median_seconds=publisher["median_full_seconds"],rtfx=publisher["full_rtfx"],
          memory_control_median_seconds=memory["api"]["median_seconds"],
          timed_api_peak_attributed_bytes=max(v["peak_bytes"]["client_plus_accelerator_nofootprint"] for k,v in memory["api"]["memory_phases"].items() if k.startswith("run_")),
          memory_note="Separate same-runtime API memory control, not RSS+MLX allocation sums. Official CLI confirmation also showed large cache allocation. Publisher was not rerun for this audit."))
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({name:{k:v for k,v in row.items() if k in ("median_seconds","rtfx","word_errors","peak_attributed_bytes")}
                      for name,row in reports.items()},indent=2))


if __name__ == "__main__":
    main()
