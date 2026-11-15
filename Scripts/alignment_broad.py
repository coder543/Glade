#!/usr/bin/env python3
"""Curate a speaker-disjoint expansion and report paired, speaker-clustered scores.

Audio, corpus annotations, model outputs and environment paths stay outside Git.
All selection happens before inference, using stable hashes rather than scores.
"""
import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import wave
import zipfile

import alignment_benchmark as bench

L2_GROUPS = [
    ["ABA", "SKA", "YBAA", "ZHAA"], ["BWC", "LXC", "NCC", "TXHC"],
    ["ASI", "RRBI", "SVBI", "TNI"], ["HJK", "HKK", "YDCK", "YKWK"],
    ["EBVS", "ERMS", "MBMPS", "NJS"], ["HQTV", "PNV", "THV", "TLV"],
]
L2_SPEAKERS = {s for group in L2_GROUPS for s in group}
EXPOSED_SCRIPTED_PROMPTS = {"arctic_a0018"}


def rank(value):
    return hashlib.sha256(("543/" + value).encode()).hexdigest()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_audio(cases):
    hashes = {}
    for case in cases:
        if case["id"] in hashes:
            raise ValueError("Duplicate audio case ID")
        value = digest(case["audio"])
        if case.get("audioSha256", value) != value:
            raise ValueError("Audio bytes do not match frozen manifest: " + case["id"])
        hashes[case["id"]] = value
    return hashes


def reference_coverage(corpus):
    if corpus == "buckeye":
        return {"coverage": "foreground-speaker-only", "interpretation":
                "Partial-transcript stress: interviewer speech can be absent from reference. "
                "Agreement to these labels is not complete-transcript alignment or ASR accuracy."}
    if corpus == "l2-scripted":
        return {"coverage": "manual-read-utterance", "interpretation":
                "Manually reviewed prompted-read reference. Independent human-redrawn timing "
                "is not established; the selected labels remain predominantly on a 10 ms grid."}
    if corpus == "l2-spontaneous":
        return {"coverage": "manual-subject-narrative", "interpretation":
                "Manually reviewed subject narrative; incidental interviewer speech was not independently audited. "
                "Most selected source boundaries remain on a 10 ms grid; annotation independence is not established."}
    raise ValueError("Unknown reference coverage for corpus: " + corpus)


def textgrid_words(text):
    """Read the manual long-format words tier; never substitute the phones tier."""
    for tier in re.split(r"(?m)^\s*item \[\d+\]:", text)[1:]:
        if not re.search(r'^\s*name = "words"\s*$', tier, re.M):
            continue
        expected = int(re.search(r"intervals: size = (\d+)", tier)[1])
        intervals = re.findall(
            r'intervals \[\d+\]:\s*xmin = (\S+)\s*xmax = (\S+)\s*text = "((?:[^\"]|\"\")*)"', tier)
        if len(intervals) != expected:
            raise ValueError("Incomplete manual words tier")
        words = []
        for start, end, label in intervals:
            label = label.replace('""', '"').strip()
            if not label or label.casefold() in {"sil", "sp", "spn", "<sil>"}:
                continue
            if len(label.split()) != 1 or not bench.normalized(label):
                raise ValueError("Manual word interval contains multiple words or a nonlexical label: " + label)
            words.append(dict(text=label, start=float(start), end=float(end)))
        if not words:
            raise ValueError("Empty manual words tier")
        return words
    raise ValueError("No manual words tier")


def validate_words(words, seconds):
    if not words:
        raise ValueError("No annotated words")
    previous = 0.0
    for word in words:
        start, end = word["start"], word["end"]
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= seconds + 1 / bench.RATE:
            raise ValueError("Annotation outside audio or nonpositive word duration")
        if start < previous - bench.EPSILON:
            raise ValueError("Overlapping or unordered word annotations")
        if len(word["text"].split()) != 1 or not bench.normalized(word["text"]):
            raise ValueError("Invalid word label")
        previous = end


def partitions(buckeye_speakers):
    # The first pilot exposed s01 and LXC, so they can never enter evaluation.
    buckeye_dev = {"s01", *sorted(set(buckeye_speakers) - {"s01"}, key=rank)[:3]}
    l2_dev = {"LXC" if "LXC" in group else min(group, key=rank) for group in L2_GROUPS}
    return {"buckeye": sorted(buckeye_dev), "l2": sorted(l2_dev)}


def prompt_development(stem):
    return stem in EXPOSED_SCRIPTED_PROMPTS or int(rank("prompt/" + stem)[:8], 16) % 4 == 0


def split_recording(words, frames, maximum=27):
    """Partition at inter-word boundaries, preserving every word exactly once."""
    validate_words(words, frames / bench.RATE)
    output, first, lower = [], 0, 0
    while first < len(words):
        last = first + 1
        while last < len(words) and words[last]["end"] - lower / bench.RATE <= maximum:
            last += 1
        if words[last - 1]["end"] - lower / bench.RATE > maximum:
            raise ValueError("A word or leading silence exceeds the duration limit")
        upper = frames if last == len(words) else math.floor(
            (words[last - 1]["end"] + words[last]["start"]) / 2 * bench.RATE)
        # A long natural pause belongs to a neighboring window, never discarded.
        upper = min(upper, lower + round(maximum * bench.RATE))
        if upper + 1 < math.ceil(words[last - 1]["end"] * bench.RATE) or upper <= lower:
            raise ValueError("Cannot cut without truncating an annotated word")
        output.append((lower, upper, [dict(w, start=w["start"] - lower / bench.RATE,
                                         end=w["end"] - lower / bench.RATE) for w in words[first:last]]))
        lower, first = upper, last
    if lower < frames:
        # These recordings must fit the runtime; don't silently drop a long tail.
        if (frames - output[-1][0]) / bench.RATE > maximum:
            raise ValueError("Trailing silence exceeds the duration limit")
        a, _, gold = output[-1]
        output[-1] = a, frames, gold
    assert sum(len(gold) for _, _, gold in output) == len(words)
    return output


def curate(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    audio = output / "audio"
    audio.mkdir()
    buckeye = Path(args.buckeye)
    l2 = Path(args.l2)
    manifest = bench.read_json(buckeye / "manifest.json")
    hashes = {p.name: digest(p) for p in l2.glob("*.zip")}
    split = partitions({s["speaker"] for s in manifest["samples"]})
    records, audit = [], []

    def add(ident, speaker, corpus, path, gold, **extra):
        samples = bench.read_audio(path)
        validate_words(gold, len(samples) / bench.RATE)
        records.append(dict(id=ident, sourceId=ident, audio=str(path.resolve()), gold=gold,
                            text=" ".join(w["text"] for w in gold), speaker=corpus.split("-")[0] + ":" + speaker,
                            group=corpus, condition="clean", seconds=len(samples) / bench.RATE,
                            split="development" if speaker in split["buckeye" if corpus == "buckeye" else "l2"] else "evaluation",
                            audioSha256=hashlib.sha256(path.read_bytes()).hexdigest(), **extra))
        records[-1]["referenceCoverage"] = reference_coverage(corpus)

    by_speaker = defaultdict(list)
    for sample in manifest["samples"]:
        by_speaker[sample["speaker"]].append(sample)
    for speaker, samples in sorted(by_speaker.items()):
        accepted = 0
        for sample in sorted(samples, key=lambda s: rank(s["id"])):
            if accepted >= args.buckeye_per_speaker:
                break
            ident = "buckeye-" + sample["id"]
            try:
                source = buckeye / sample["audio"]
                gold = [dict(text=w["word"], start=w["start_ms"] / 1000, end=w["end_ms"] / 1000)
                        for w in sample["words"]]
                duration = len(bench.read_audio(source)) / bench.RATE
                validate_words(gold, duration)
                if duration > 27:
                    raise ValueError("Buckeye clip exceeds 27 seconds")
                path = audio / (ident + ".wav")
                shutil.copyfile(source, path)
                add(ident, speaker, "buckeye", path, gold, declaredSeconds=sample["duration_s"])
                accepted += 1
            except (ValueError, wave.Error) as error:
                audit.append(dict(id=ident, reason=str(error)))
        if not accepted:
            raise ValueError("No eligible Buckeye samples for " + speaker)

    # Development and evaluation scripted prompts are disjoint as well as speakers.
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        for archive in sorted(l2.glob("*.zip")):
            narrative = archive.stem == "suitcase_corpus"
            with zipfile.ZipFile(archive) as z:
                annotations = [n for n in z.namelist() if "/annotation/" in n and n.endswith(".TextGrid")]
                if not annotations:
                    raise ValueError("Archive lacks manual annotations: " + archive.name)
                accepted = 0
                for name in sorted(annotations, key=rank):
                    stem = Path(name).stem
                    speaker = stem.upper() if narrative else archive.stem
                    if speaker not in L2_SPEAKERS:
                        raise ValueError("Unknown L2 speaker: " + speaker)
                    if not narrative:
                        if accepted >= args.scripted_per_speaker:
                            break
                        if prompt_development(stem) != (speaker in split["l2"]):
                            continue
                    ident = "l2-" + ("spontaneous" if narrative else "scripted") + "-" + speaker + "-" + stem
                    try:
                        gold = textgrid_words(z.read(name).decode("utf-8-sig"))
                        wav_name = name.replace("/annotation/", "/wav/").replace(".TextGrid", ".wav")
                        raw = temp / "source.wav"
                        raw.write_bytes(z.read(wav_name))
                        canonical = temp / "canonical.wav"
                        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw),
                                        "-ac", "1", "-ar", str(bench.RATE), "-c:a", "pcm_s16le", str(canonical)], check=True)
                        samples = bench.read_audio(canonical)
                        validate_words(gold, len(samples) / bench.RATE)
                        windows = split_recording(gold, len(samples)) if narrative else [(0, len(samples), gold)]
                        for index, (lower, upper, words) in enumerate(windows):
                            case_id = ident + f"-{index:02d}"
                            path = audio / (case_id + ".wav")
                            bench.write_audio(path, samples[lower:upper])
                            add(case_id, speaker, "l2-spontaneous" if narrative else "l2-scripted", path, words,
                                annotationFile=name, sourceArchive=archive.name,
                                sourceArchiveSha256=hashes[archive.name], samples=[lower, upper], sourceRecordingId=ident)
                        accepted += 1
                    except (ValueError, KeyError, UnicodeError) as error:
                        audit.append(dict(id=ident, annotationFile=name, reason=str(error)))
                if not narrative and not accepted:
                    raise ValueError("No eligible manual annotations in " + archive.name)
    bench.write_json(output / "corpus.json", records)
    bench.write_json(output / "audit.json", audit)
    bench.write_json(output / "selection.json", dict(seed=543, speakerPartitions=split,
        buckeyePerSpeaker=args.buckeye_per_speaker, scriptedPerSpeaker=args.scripted_per_speaker,
        inputArchives=hashes, exposedScriptedPrompts=sorted(EXPOSED_SCRIPTED_PROMPTS),
        promptSplit="Previously exposed prompts always development; otherwise SHA256('543/prompt/' + prompt_id) first32bits modulo4: zero development, others evaluation",
        buckeyeManifestSha256=digest(buckeye / "manifest.json"),
        selection="Stable hash order, annotation/audio validation only; no model output or score used."))
    print(len(records), "clean cases;", sum(len(c["gold"]) for c in records), "word instances;",
          len({c["speaker"] for c in records}), "speakers;", len(audit), "audited exclusions")


def augment(args):
    clean = bench.read_json(args.corpus)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    backgrounds = [bench.read_audio(p) for p in args.interference]
    records = list(clean)
    grouped = defaultdict(list)
    for case in clean:
        grouped[(case["group"], case["speaker"])].append(case)
    for _, cases in sorted(grouped.items()):
        for case in sorted(cases, key=lambda c: rank("noise/" + c["id"]))[:args.per_speaker]:
            samples = bench.read_audio(case["audio"])
            for condition, snr in [("white10dB", 10), ("white0dB", 0), ("speech10dB", 10)]:
                seed = int(rank(case["id"] + "/" + condition)[:16], 16)
                rng = random.Random(seed)
                if condition.startswith("white"):
                    noise = [rng.gauss(0, 1) for _ in samples]
                else:
                    starts = [rng.randrange(len(x)) for x in backgrounds]
                    noise = [sum(x[(i + start) % len(x)] for x, start in zip(backgrounds, starts)) for i in range(len(samples))]
                gain = math.sqrt(sum(x*x for x in samples) / sum(x*x for x in noise)) * 10 ** (-snr / 20)
                mixed = [x + gain*n for x, n in zip(samples, noise)]
                peak = max(1, max(abs(x) for x in mixed) / 0.95)
                path = output / (case["id"] + "-" + condition + ".wav")
                bench.write_audio(path, [x/peak for x in mixed])
                records.append(dict(case, id=case["id"] + "-" + condition, audio=str(path.resolve()),
                                    audioSha256=hashlib.sha256(path.read_bytes()).hexdigest(), condition=condition, snr=snr, seed=seed))
    bench.write_json(output / "corpus.json", records)
    bench.write_json(output / "interference.json", [{"sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in args.interference])
    print(len(records), "total cases;", round(sum(c["seconds"] for c in records) / 3600, 2), "audio hours")


def run(args):
    """Bound long runs without losing completed cases to a later process failure."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not (output / "identity.json").is_file():
        raise ValueError("Cannot adopt existing reports without their original run identity")
    cases = bench.read_json(args.corpus)
    if args.batch < 1 or args.mode not in {"native", "mfa", "qwen"}:
        raise ValueError("Invalid batch size or inference mode")
    identity = dict(mode=args.mode, corpusSha256=digest(args.corpus), executableSha256=digest(args.executable),
                    audioSha256=verified_audio(cases),
                    modelFiles={str(p.relative_to(args.model)): digest(p) for p in sorted(Path(args.model).rglob("*"))
                                if p.is_file() and ".cache" not in p.parts and ".git" not in p.parts})
    identity_path = output / "identity.json"
    if identity_path.exists():
        if bench.read_json(identity_path) != identity:
            raise ValueError("Resume model, executable or corpus changed")
    else:
        bench.write_json(identity_path, identity)
    reports = []
    for index in range(0, len(cases), args.batch):
        batch = cases[index:index + args.batch]
        manifest = output / f"input-{index:05d}.json"
        report = output / f"report-{index:05d}.json"
        if manifest.exists():
            if bench.read_json(manifest) != batch:
                raise ValueError("Resume input differs from retained batch")
        else:
            bench.write_json(manifest, batch)
        command = [args.executable, "--mode", args.mode, "--model", args.model, "--corpus", str(manifest),
                   "--output", str(report), "--runs", "1"]
        if not report.exists():
            attempt = 0
            while (output / f"log-{index:05d}-attempt-{attempt}.txt").exists():
                attempt += 1
            with (output / f"log-{index:05d}-attempt-{attempt}.txt").open("x") as log:
                subprocess.run(command, stdout=log, stderr=log, check=True)
        value = bench.read_json(report)
        if value["mode"] != args.mode or [c["id"] for c in value["clips"]] != [c["id"] for c in batch]:
            raise ValueError("Report does not match batch")
        receipt = dict(audioSha256={c["id"]: identity["audioSha256"][c["id"]] for c in batch},
                       reportSha256=digest(report), inputSha256=digest(manifest))
        receipt_path = output / f"receipt-{index:05d}.json"
        if receipt_path.exists():
            if bench.read_json(receipt_path) != receipt:
                raise ValueError("Retained batch receipt differs")
        else:
            bench.write_json(receipt_path, receipt)
        reports.append(value)
        print(args.mode, min(index + args.batch, len(cases)), "/", len(cases), flush=True)
    merged = dict(mode=args.mode, clips=[c for r in reports for c in r["clips"]],
        batches=[{k: v for k, v in r.items() if k != "clips"} for r in reports],
        timingScope="Single measured accuracy call per input; one initial warmup per batch. Individual prepared-call times exclude per-batch preparation and file I/O.")
    merged_path = output / "merged.json"
    if merged_path.exists():
        if bench.read_json(merged_path) != merged:
            raise ValueError("Retained merged report differs")
    else:
        bench.write_json(merged_path, merged)


def cluster_interval(treatment, baseline=None, repetitions=2000):
    """Paired bootstrap of speakers, not words, clips or augmented replicas.

    Each value is (successful label-matched edges, reference+predicted words).
    The ratio equals boundary F1. Matching speaker keys keeps pairing intact.
    """
    speakers = sorted(treatment)
    if not speakers or repetitions < 1:
        raise ValueError("Bootstrap requires speakers and positive repetitions")
    if baseline is not None and set(baseline) != set(treatment):
        raise ValueError("Paired bootstrap speaker sets differ")
    rng = random.Random(543)
    def ratio(values, sample):
        numerator = sum(values[s][0] for s in sample)
        denominator = sum(values[s][1] for s in sample)
        if denominator == 0:
            raise ValueError("Empty bootstrap denominator")
        return numerator / denominator
    draws = []
    for _ in range(repetitions):
        sample = rng.choices(speakers, k=len(speakers))
        value = ratio(treatment, sample)
        if baseline is not None:
            value -= ratio(baseline, sample)
        draws.append(value)
    draws.sort()
    return [draws[math.floor(0.025 * (len(draws) - 1))], draws[math.ceil(0.975 * (len(draws) - 1))]]


def clustered_counts(rows, cases):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        key = cases[row["case"]]["speaker"]
        counts[key][0] += sum(abs(v) <= 0.05 + bench.EPSILON for v in row["signedErrors"])
        counts[key][1] += row["referenceWords"] + row["predictedWords"]
    return dict(counts)


def summarize(args):
    cases = {c["id"]: c for c in bench.read_json(args.corpus)}
    scored = bench.read_json(args.scores)
    rows = [r for r in scored["rows"] if r["run"] == 0]
    noisy_sources = {c["sourceId"] for c in cases.values() if c["condition"] != "clean"}
    groups = defaultdict(list)
    for row in rows:
        c = cases[row["case"]]
        groups[(c["split"], c["group"], c["condition"], row["track"], row["method"])].append(row)
        if c["condition"] == "clean" and c["sourceId"] in noisy_sources:
            groups[(c["split"], c["group"], "clean-noise-matched", row["track"], row["method"])].append(row)
    summaries = []
    for (split, corpus, condition, track, method), selected in sorted(groups.items()):
        stats = bench.summarize(selected)
        clusters = clustered_counts(selected, cases)
        baseline = groups.get((split, corpus, condition, track, "independent-mfa"))
        if baseline is not None and {r["case"] for r in baseline} != {r["case"] for r in selected}:
            raise ValueError("Paired comparison cases differ")
        summaries.append(dict(split=split, corpus=corpus, condition=condition, track=track, method=method,
            referenceCoverage=reference_coverage(corpus),
            **stats, speakers=len(clusters), clips=len(selected), failedClips=sum(r["failed"] for r in selected),
            f1SpeakerBootstrap95=cluster_interval(clusters),
            f1DifferenceFromMFASpeakerBootstrap95=cluster_interval(clusters, clustered_counts(baseline, cases)) if baseline else None,
            processingSeconds=sum(r["seconds"] for r in selected),
            alignmentSeconds=sum(r["alignmentSeconds"] for r in selected)))
    clean = [c for c in cases.values() if c["condition"] == "clean"]
    if len({c["sourceId"] for c in clean}) != len(clean):
        raise ValueError("Duplicate source clips in clean corpus")
    bench.write_json(args.output, dict(summaries=summaries,
        sourceWordInstances=sum(len(c["gold"]) for c in clean), speakers=len({c["speaker"] for c in clean}),
        sourceCases=len(clean), totalCases=len(cases),
        protocol="Frozen pilot policies. First/only measured pass; paired percentile bootstrap (2,000 draws, seed543) resamples physical speakers within each corpus/split/condition. Buckeye has foreground-only references: its scores are partial-reference agreement/stress, not ordinary full-transcript alignment or ASR accuracy. Corpus results must remain separate. Replicas and narrative windows from a speaker are one cluster. Intervals quantify speaker variation conditional on these prompts; they are not a claim of population-wide English accuracy."))
    for s in summaries:
        if s["split"] == "evaluation" and s["condition"] == "clean" and s["track"] == "asr":
            print(s["corpus"], s["method"], round(100*s["boundaryF1_50ms"], 2), "F1", s["matchedWords"], "/", s["referenceWords"], "matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("curate")
    for name in ["buckeye", "l2", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--buckeye-per-speaker", type=int, default=20)
    p.add_argument("--scripted-per-speaker", type=int, default=12)
    p.set_defaults(function=curate)
    p = commands.add_parser("augment")
    for name in ["corpus", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--interference", nargs=2, required=True)
    p.add_argument("--per-speaker", type=int, default=2)
    p.set_defaults(function=augment)
    p = commands.add_parser("run")
    for name in ["corpus", "output", "executable", "model", "mode"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--batch", type=int, default=100)
    p.set_defaults(function=run)
    p = commands.add_parser("summarize")
    for name in ["corpus", "scores", "output"]:
        p.add_argument("--" + name, required=True)
    p.set_defaults(function=summarize)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
