#!/usr/bin/env python3
"""Controlled alignment experiments. No model inference or corpus data in this file.

Word references remain frozen. Added interference has no time shift. Stitched
recordings are explicitly synthetic, not naturally occurring conversations.
"""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import unicodedata
import wave

RATE = 16000
EPSILON = 1e-9  # Binary roundoff only; far below one 16kHz PCM sample.


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_audio(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected canonical 16kHz mono signed 16-bit PCM")
        samples = array.array("h", stream.readframes(stream.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    return [sample / 32768 for sample in samples]


def write_audio(path, samples):
    pcm = array.array("h", [round(max(-1, min(32767 / 32768, x)) * 32768) for x in samples])
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def word(value):
    return {"text": value["text"], "start": value.get("start", value.get("startSeconds")),
            "end": value.get("end", value.get("endSeconds")),
            "estimated": value.get("isEstimated") is True or value.get("estimated") is True}


def matched_words(reference, prediction):
    """Text-only minimum-edit matching; timestamp quality never picks a mapping."""
    a, b = [normalized(w["text"]) for w in reference], [normalized(w["text"]) for w in prediction]
    if not all(a):
        raise ValueError("Empty normalized reference word label")
    costs = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        costs[i][0] = i
    for j in range(len(b) + 1):
        costs[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            costs[i][j] = min(costs[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                              costs[i - 1][j] + 1, costs[i][j - 1] + 1)
    pairs, i, j = [], len(a), len(b)
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))


def errors(reference, prediction):
    if any(not math.isfinite(w[k]) for w in prediction for k in ("start", "end")):
        raise ValueError("Nonfinite predicted boundary")
    if any(w["start"] < 0 or w["end"] < w["start"] for w in prediction):
        raise ValueError("Invalid predicted boundary")
    pairs = matched_words(reference, prediction)
    signed = [prediction[j][edge] - reference[i][edge]
              for i, j in pairs for edge in ("start", "end")]
    return {"referenceWords": len(reference), "predictedWords": len(prediction),
            "matchedWords": len(pairs), "signedErrors": signed,
            "estimatedWords": sum(w.get("estimated", False) for w in prediction)}


def summarize(rows):
    signed = [e for row in rows for e in row["signedErrors"]]
    absolute = sorted(abs(e) for e in signed)
    reference = sum(r["referenceWords"] for r in rows)
    predicted = sum(r["predictedWords"] for r in rows)
    result = {"referenceWords": reference, "predictedWords": predicted,
              "matchedWords": sum(r["matchedWords"] for r in rows),
              "estimatedWords": sum(r["estimatedWords"] for r in rows)}
    result["coverage"] = result["matchedWords"] / reference if reference else None
    for threshold in (0.025, 0.05, 0.1, 0.3, 1.0):
        hits = sum(e <= threshold + EPSILON for e in absolute)
        # Word-start and word-end F1, with exact word labels required. Every
        # reference/prediction edge participates, including failed/unmatched words.
        result[f"boundaryF1_{round(threshold * 1000)}ms"] = (
            hits / (reference + predicted) if reference + predicted else None)
    if absolute:
        result.update(boundaryMAE_ms=statistics.mean(absolute) * 1000,
                      median_ms=statistics.median(absolute) * 1000,
                      p95_ms=absolute[math.ceil(0.95 * len(absolute)) - 1] * 1000,
                      max_ms=absolute[-1] * 1000,
                      bias_ms=statistics.mean(signed) * 1000,
                      over100ms=sum(e > 0.1 + EPSILON for e in absolute),
                      over300ms=sum(e > 0.3 + EPSILON for e in absolute),
                      over1s=sum(e > 1 + EPSILON for e in absolute))
    return result


def prepare(args):
    source, root, output = read_json(args.source), Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    audio = output / "audio"
    audio.mkdir(exist_ok=True)
    originals = []
    backgrounds = [read_audio(path) for path in args.interference]
    if len(backgrounds) != 2:
        raise ValueError("Supply two held-out speech-interference recordings")
    for item in source:
        samples = read_audio(root / item["audio"])
        originals.append((dict(item, group="individual", speaker=(
            "buckeye-s0101a" if item["id"].startswith("buckeye") else item["id"])), samples))
    # Create longer contexts with alternating source speakers and real pauses.
    # These references come only from source annotations plus exact sample offsets.
    ordered = [originals[0], *originals[2:8], originals[1], *originals[8:]]
    stitched, gold, components, signal = [], [], [], []
    for index, (item, samples) in enumerate(ordered):
        pause = [0.15, 0.8, 2.5][index % 3] if signal else 0
        if signal and (len(signal) + round(pause * RATE) + len(samples)) / RATE > 27:
            stitched.append(({"id": f"stitched-{len(stitched):02d}", "text": " ".join(w["text"] for w in gold),
                              "gold": gold, "group": "stitched", "components": components}, signal))
            gold, components, signal, pause = [], [], [], 0
        signal += [0.0] * round(pause * RATE)
        offset = len(signal) / RATE
        gold += [dict(w, start=w["start"] + offset, end=w["end"] + offset, speaker=item["speaker"])
                 for w in item["gold"]]
        components.append({"id": item["id"], "offset": offset})
        signal += samples
    if signal:
        stitched.append(({"id": f"stitched-{len(stitched):02d}", "text": " ".join(w["text"] for w in gold),
                          "gold": gold, "group": "stitched", "components": components}, signal))
    cases = []
    for index, (item, samples) in enumerate(originals + stitched):
        for condition, snr in [("clean", None), ("white10dB", 10), ("white0dB", 0), ("speech10dB", 10)]:
            seed = int.from_bytes(hashlib.sha256(f"{args.seed}/{item['id']}/{condition}".encode()).digest()[:8], "big")
            rng = random.Random(seed)
            mixed = list(samples)
            if snr is not None:
                if condition.startswith("white"):
                    interference = [rng.gauss(0, 1) for _ in samples]
                else:
                    # Two held-out public voices as interference; their words are
                    # deliberately absent from the foreground transcript.
                    others = [(waveform, rng.randrange(len(waveform))) for waveform in backgrounds]
                    interference = [sum(other[(i + offset) % len(other)] for other, offset in others)
                                    for i in range(len(samples))]
                energy = sum(x * x for x in samples)
                scale = math.sqrt(energy / sum(x * x for x in interference)) * 10 ** (-snr / 20)
                mixed = [x + scale * n for x, n in zip(samples, interference)]
                gain = min(1, 0.95 / max(abs(x) for x in mixed))
                mixed = [x * gain for x in mixed]
            ident = item["id"] + "-" + condition
            path = audio / (ident + ".wav")
            write_audio(path, mixed)
            cases.append(dict(item, id=ident, audio=str(path.resolve()), condition=condition,
                              seconds=len(samples) / RATE, seed=seed, snr=snr,
                              sourceGroups=sorted({w.get("speaker", item.get("speaker")) for w in item["gold"]}),
                              audioSha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_json(output / "corpus.json", cases)
    write_json(output / "provenance.json", {"sourceManifestSha256": hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
               "sourceDataset": "English alignment pilot; 26 public clips, 315 human-labeled words",
               "signalChanges": "Additive Gaussian noise or two-voice speech interference; full-clip RMS SNR; peak normalization; no time shifts.",
               "stitched": "Synthetic turn-taking; source annotation times shifted by integer sample offsets. Not natural meeting audio.",
               "conditions": ["clean", "white10dB", "white0dB", "speech10dB"], "seed": args.seed})
    write_json(output / "interference.json", [{"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               "seconds": len(samples) / RATE} for path, samples in zip(args.interference, backgrounds)])
    print(len(cases), "cases", round(sum(c["seconds"] for c in cases), 2), "audio seconds")


def reports(path):
    return {c["id"]: c for c in read_json(path)["clips"]}


def asr_manifest(args):
    native = reports(args.native)
    cases = read_json(args.corpus)
    for case in cases:
        run = native[case["id"]]["runs"][0]
        case["text"] = "" if run.get("error") else run["text"]
        case["recognitionError"] = run.get("error")
    write_json(args.output, cases)


def windows(text, coarse, duration, target=4, padding=1.5):
    if not math.isfinite(target) or target <= 0 or not math.isfinite(padding) or padding < 0:
        raise ValueError("Window target must be positive and padding nonnegative")
    labels = text.split()
    coarse = [word(w) for w in coarse]
    if ([normalized(w) for w in labels] != [normalized(w["text"]) for w in coarse]
            or not coarse or not all(normalized(w) for w in labels)):
        raise ValueError("coarse timings do not cover the exact transcript")
    if any(not math.isfinite(w[k]) for w in coarse for k in ("start", "end")):
        raise ValueError("nonfinite coarse timing")
    if any(w["start"] < 0 or w["end"] < w["start"] or w["end"] > duration + 0.05 for w in coarse):
        raise ValueError("coarse timing outside clip")
    if any(a["start"] > b["start"] + EPSILON or a["end"] > b["end"] + EPSILON for a, b in zip(coarse, coarse[1:])):
        raise ValueError("coarse timings are not in transcript order")
    groups, first = [], 0
    for i, timing in enumerate(coarse):
        if timing["end"] - coarse[first]["start"] >= target or i == len(coarse) - 1:
            groups.append((first, i + 1))
            first = i + 1
    result = []
    for own_start, own_end in groups:
        lower = max(0, math.floor((coarse[own_start]["start"] - padding) * RATE))
        upper = min(round(duration * RATE), math.ceil((coarse[own_end - 1]["end"] + padding) * RATE))
        first = next(i for i, w in enumerate(coarse) if i <= own_start and w["end"] >= lower / RATE)
        last = max(i + 1 for i, w in enumerate(coarse) if i >= own_end - 1 and w["start"] <= upper / RATE)
        result.append({"samples": [lower, upper], "text": " ".join(labels[first:last]),
                       "first": first, "last": last, "owned": [own_start, own_end]})
    return result


def plans(args):
    cases, native = read_json(args.corpus), reports(args.native)
    qref, qasr = reports(args.qwen_reference), reports(args.qwen_asr)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    jobs, variants, keys = [], [], {}
    def job(case, samples, text):
        key = (case["id"], *samples, text)
        if key not in keys:
            ident = f"job-{len(jobs):05d}"
            path = output / (ident + ".wav")
            write_audio(path, read_audio(case["audio"])[samples[0]:samples[1]])
            jobs.append({"id": ident, "audio": str(path.resolve()), "text": text})
            keys[key] = ident
        return keys[key]
    for case in cases:
        native_run = native[case["id"]]["runs"][0]
        for track, text, guides in [
                ("reference", case["text"], [("qwen", qref[case["id"]]["runs"][0])]),
                ("asr", "" if native_run.get("error") else native_run["text"],
                 [("native", native_run), ("qwen", qasr[case["id"]]["runs"][0])])]:
            text = " ".join(text.split())
            entire = job(case, [0, round(case["seconds"] * RATE)], text)
            variants.append({"case": case["id"], "track": track, "method": "independent-mfa", "whole": entire})
            for name, guide in guides:
                variant = {"case": case["id"], "track": track, "method": name + "-guided-mfa", "whole": entire, "guide": name}
                try:
                    plan = windows(text, guide["words"], case["seconds"], args.target, args.padding)
                    for window in plan:
                        window["job"] = job(case, window["samples"], window["text"])
                    variant["windows"] = plan
                except ValueError as error:
                    variant["planningError"] = str(error)
                variants.append(variant)
    write_json(output / "corpus.json", jobs)
    write_json(output / "plans.json", {"targetSeconds": args.target, "paddingSeconds": args.padding, "variants": variants})
    print(len(jobs), "unique MFA jobs for", len(variants), "variants")


def usable_guide(guide, text, duration):
    candidate = [word(w) for w in guide["words"]]
    expected = [normalized(w) for w in text.split()]
    if (guide.get("error") or [normalized(w["text"]) for w in candidate] != expected
            or any(not math.isfinite(w[k]) for w in candidate for k in ("start", "end"))
            or any(w["start"] < 0 or w["end"] < w["start"] or w["end"] > duration + 0.05 for w in candidate)
            or any(a["start"] > b["start"] + EPSILON or a["end"] > b["end"] + EPSILON for a, b in zip(candidate, candidate[1:]))):
        return None
    return candidate


def repair_words(primary, backup, replace):
    """Preserve stable words; expand repairs if mixed sources cross a boundary."""
    replace = set(replace)
    if len(primary) != len(backup):
        primary, replace = backup, set(range(len(backup)))
    while True:
        result = [backup[i] if i in replace else w for i, w in enumerate(primary)]
        expanded = set(replace)
        for i in range(1, len(result)):
            if result[i - 1]["end"] > result[i]["start"] + EPSILON and not {i - 1, i} <= replace:
                expanded.update([i - 1, i])
        if expanded == replace:
            return result, len(replace)
        replace = expanded


def selective(variant, mfa, run, guide, local):
    whole_clip = mfa[variant["whole"]]
    whole = whole_clip["runs"][run]
    base = [word(w) for w in whole["words"]]
    if (not local and not whole.get("error") and not any(w["estimated"] for w in base)
            and [normalized(w["text"]) for w in base] == [normalized(w) for w in whole["text"].split()]):
        return base, whole["seconds"], False, False, 0, None
    backup = usable_guide(guide, whole["text"], whole_clip["audioSeconds"])
    if backup is None:
        return base, whole["seconds"], True, bool(whole.get("error")), 0, "guide validation failed; using full MFA"
    if not local:
        replace = {i for i, w in enumerate(base) if w["estimated"]}
        if [normalized(w["text"]) for w in base] != [normalized(w["text"]) for w in backup]:
            base, replace = backup, set(range(len(backup)))
        result, count = repair_words(base, backup, replace)
        return result, whole["seconds"], bool(count), False, count, f"repaired {count} disputed words" if count else None
    if "windows" not in variant:
        return backup, 0, True, False, len(backup), "local planning failed; retaining original guide"
    result, replace, observations, consumed, seconds = [None] * len(backup), set(), {}, set(), 0
    for window in variant["windows"]:
        row = mfa[window["job"]]["runs"][run]
        if window["job"] not in consumed:
            consumed.add(window["job"])
            seconds += row["seconds"]
        values = [word(w) for w in row["words"]]
        if row.get("error") or [normalized(w["text"]) for w in values] != [normalized(w) for w in window["text"].split()]:
            for i in range(*window["owned"]):
                result[i] = backup[i]
                replace.add(i)
            continue
        for local_index, value in enumerate(values):
            index = window["first"] + local_index
            value["start"] += window["samples"][0] / RATE
            value["end"] += window["samples"][0] / RATE
            for previous in observations.get(index, []):
                if max(abs(previous[edge] - value[edge]) for edge in ("start", "end")) > 0.1 + EPSILON:
                    replace.add(index)
            observations.setdefault(index, []).append(value)
            if window["owned"][0] <= index < window["owned"][1]:
                result[index] = value
                if value["estimated"]:
                    replace.add(index)
    if any(w is None for w in result):
        raise ValueError("Selective refinement lost word ownership")
    result, count = repair_words(result, backup, replace)
    return result, seconds, True, False, count, f"repaired {count} disputed words" if count else None


def assemble(variant, mfa, run, guide=None):
    whole = mfa[variant["whole"]]["runs"][run]
    if guide is not None and usable_guide(guide, whole["text"], mfa[variant["whole"]]["audioSeconds"]) is None:
        guide = None
    fallback = [word(w) for w in (guide["words"] if guide is not None else whole["words"])]
    fallback_failed = bool((guide if guide is not None else whole).get("error"))
    if "windows" not in variant:
        return fallback, 0 if guide is not None else whole["seconds"], variant.get("planningError"), fallback_failed
    if all(w["job"] == variant["whole"] for w in variant["windows"]):
        uncertain = bool(whole.get("error")) or any(word(w)["estimated"] for w in whole["words"])
        if guide is not None and uncertain:
            return fallback, whole["seconds"], "full-context refinement unreliable", fallback_failed
        return [word(w) for w in whole["words"]], whole["seconds"], None, bool(whole.get("error"))
    predicted, elapsed, failure, observations, consumed = [], 0, None, {}, set()
    for window in variant["windows"]:
        row = mfa[window["job"]]["runs"][run]
        if window["job"] not in consumed:
            elapsed += row["seconds"]
            consumed.add(window["job"])
        timed = [word(w) for w in row["words"]]
        if row.get("error") or [normalized(w["text"]) for w in timed] != [normalized(w) for w in window["text"].split()]:
            failure = "local MFA did not preserve the complete context transcript"
            break
        offset = window["samples"][0] / RATE
        for local, value in enumerate(timed):
            value["start"] += offset
            value["end"] += offset
            index = window["first"] + local
            observations.setdefault(index, []).append(value)
            if window["owned"][0] <= index < window["owned"][1]:
                predicted.append(value)
                if value["estimated"]:
                    failure = "local acoustic search unstable"
        for values in observations.values():
            if any(max(abs(v[edge] - values[0][edge]) for edge in ("start", "end")) > 0.1 + EPSILON for v in values[1:]):
                failure = "overlapping refinement windows disagree"
        if any(a["end"] > b["start"] + EPSILON for a, b in zip(predicted, predicted[1:])):
            failure = "refined windows crossed word boundaries"
        if failure:
            break
    if failure:
        extra = 0 if guide is not None or variant["whole"] in consumed else whole["seconds"]
        return fallback, elapsed + extra, failure, fallback_failed
    return predicted, elapsed, None, False


def score(args):
    cases = {c["id"]: c for c in read_json(args.corpus)}
    native, qref, qasr, mfa = map(reports, (args.native, args.qwen_reference, args.qwen_asr, args.mfa))
    plan = read_json(args.plans)
    rows = []
    for case in cases.values():
        for method, track, report in [("native", "asr", native), ("qwen", "reference", qref), ("qwen", "asr", qasr)]:
            for run, record in enumerate(report[case["id"]]["runs"]):
                timed = [word(w) for w in record["words"]]
                recognition_failed = track == "asr" and bool(native[case["id"]]["runs"][run].get("error"))
                if recognition_failed:
                    timed = []
                processing = record["seconds"]
                if track == "asr" and method != "native":
                    processing += native[case["id"]]["runs"][run]["seconds"]
                alignment = 0 if method == "native" else record["seconds"]
                if recognition_failed:
                    processing, alignment = native[case["id"]]["runs"][run]["seconds"], 0
                rows.append(dict(case=case["id"], track=track, method=method, run=run,
                    seconds=processing, alignmentSeconds=alignment,
                    failed=recognition_failed or bool(record.get("error")), words=timed,
                    **errors(case["gold"], timed)))
    variants = []
    for original in plan["variants"]:
        variants.append(original)
        if original["method"] != "independent-mfa":
            variants.append(dict(original, method=original["method"] + "-keep-guide", keepGuide=True))
            variants.append(dict(original, method=original["method"] + "-selective", selective=True))
            variants.append(dict(original, method="mfa-first-" + original["guide"] + "-repair", selective=True, fullRepair=True))
    for variant in variants:
        case = cases[variant["case"]]
        for run in range(len(mfa[variant["whole"]]["runs"])):
            repaired = 0
            if variant["method"] == "independent-mfa":
                row = mfa[variant["whole"]]["runs"][run]
                timed, seconds, reason, failed = [word(w) for w in row["words"]], row["seconds"], None, bool(row.get("error"))
            else:
                source = native if variant["guide"] == "native" else (qref if variant["track"] == "reference" else qasr)
                guide_row = source[case["id"]]["runs"][run]
                need_guide = True
                if variant.get("selective"):
                    timed, seconds, need_guide, failed, repaired, reason = selective(
                        variant, mfa, run, guide_row, local=not variant.get("fullRepair"))
                else:
                    timed, seconds, reason, failed = assemble(
                        variant, mfa, run, guide=guide_row if variant.get("keepGuide") else None)
                if variant["guide"] == "qwen" and need_guide:
                    guide = qref if variant["track"] == "reference" else qasr
                    seconds += guide[case["id"]]["runs"][run]["seconds"]
            processing = seconds
            recognition_failed = variant["track"] == "asr" and bool(native[case["id"]]["runs"][run].get("error"))
            if recognition_failed:
                timed, failed = [], True
            if variant["track"] == "asr":
                processing += native[case["id"]]["runs"][run]["seconds"]
            if recognition_failed:
                processing, seconds = native[case["id"]]["runs"][run]["seconds"], 0
                reason, repaired = None, 0
            rows.append(dict(case=case["id"], track=variant["track"], method=variant["method"], run=run,
                             seconds=processing, alignmentSeconds=seconds, fallbackReason=reason, failed=failed, words=timed,
                             repairedWords=repaired,
                             **errors(case["gold"], timed)))
    summaries = []
    for group in sorted({c["group"] for c in cases.values()}):
        for condition in sorted({c["condition"] for c in cases.values()}):
            for track, method in sorted({(r["track"], r["method"]) for r in rows}):
                selected = [r for r in rows if cases[r["case"]]["group"] == group and cases[r["case"]]["condition"] == condition
                            and (r["track"], r["method"]) == (track, method)]
                first = [r for r in selected if r["run"] == 0]
                if not first:
                    continue
                elapsed = [sum(r["seconds"] for r in selected if r["run"] == run) for run in sorted({r["run"] for r in selected})]
                summaries.append(dict(group=group, condition=condition, track=track, method=method,
                    **summarize(first), seconds=statistics.median(elapsed), secondsSamples=elapsed,
                    fallbackClips=sum(bool(r.get("fallbackReason")) for r in first), failedClips=sum(r["failed"] for r in first),
                    repairedWords=sum(r.get("repairedWords", 0) for r in first),
                    clips=len(first), audioSeconds=sum(cases[r["case"]]["seconds"] for r in first)))
    write_json(args.output, {"summaries": summaries, "rows": rows,
        "protocol": "Word-start/end errors after fixed text-only edit matching. F1 includes every reference/predicted edge; estimates remain scored. First measured pass supplies accuracy; all passes retained. Median of summed same-index prepared call durations; preparation, initial warmup, per-call MFA re-preparation, file I/O and model-switch overhead excluded. ASR track includes the same recognition call in every approach; reference track has a supplied transcript. Guided Qwen includes guide time even if no repair is needed; native guide is already available from ASR. On unstable/crossing/context-disagreeing paths, refinement either retries full MFA, retains the whole guide (-keep-guide), or replaces only disputed words (-selective). MFA-first repair controls invoke their backup only when the full MFA pass is unreliable. No human timestamps choose repairs. Actual-prefix/fallback work is included; duplicate jobs reused.",
        "targetSeconds": plan["targetSeconds"], "paddingSeconds": plan["paddingSeconds"]})
    for s in summaries:
        print(s["group"], s["condition"], s["track"], s["method"],
              round(s.get("boundaryMAE_ms", 0), 1), "ms", round(s["boundaryF1_50ms"] or 0, 3), "F1", s["fallbackClips"], "fallbacks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    for name in ("source", "root", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--seed", type=int, default=543)
    p.add_argument("--interference", nargs=2, required=True)
    p.set_defaults(function=prepare)
    p = commands.add_parser("asr-manifest")
    for name in ("corpus", "native", "output"):
        p.add_argument("--" + name, required=True)
    p.set_defaults(function=asr_manifest)
    p = commands.add_parser("plans")
    for name in ("corpus", "native", "qwen-reference", "qwen-asr", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--target", type=float, default=4)
    p.add_argument("--padding", type=float, default=1.5)
    p.set_defaults(function=plans)
    p = commands.add_parser("score")
    for name in ("corpus", "native", "qwen-reference", "qwen-asr", "mfa", "plans", "output"):
        p.add_argument("--" + name, required=True)
    p.set_defaults(function=score)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
