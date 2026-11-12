"""Compare streaming context lengths while scoring the same recent audio.

References and word boundaries must be frozen before inference. The corpus
contains cases with absolute source-sample word spans and same-endpoint WAVs.
Requires whisper-normalizer==0.1.15 in a venv; scoring tests use only stdlib.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time
import wave


def score_tail(reference, hypothesis, first_scored_word):
    """Project a full-window Levenshtein alignment onto a reference suffix.

    Backtracking prefers exact matches, substitutions, deletions, then insertions.
    An insertion is attached to the following reference word; trailing insertions
    attach to the end. Thus insertions immediately before the suffix are counted.
    Earlier-context substitutions/deletions and earlier insertions are excluded.
    """
    if not 0 <= first_scored_word < len(reference):
        raise ValueError("the scored suffix must contain reference words")
    n, m = len(reference), len(hypothesis)
    costs = [list(range(m + 1))]
    for i in range(1, n + 1):
        row = [i]
        for j in range(1, m + 1):
            row.append(min(costs[i - 1][j] + 1, row[j - 1] + 1,
                           costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])))
        costs.append(row)
    operations = []
    i, j = n, m
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            kind = "hit" if reference[i - 1] == hypothesis[j - 1] else "substitution"
            operations.append(dict(kind=kind, referenceIndex=i - 1,
                                   reference=reference[i - 1], hypothesis=hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            operations.append(dict(kind="deletion", referenceIndex=i - 1,
                                   reference=reference[i - 1], hypothesis=None))
            i -= 1
        else:
            operations.append(dict(kind="insertion", referenceIndex=i,
                                   reference=None, hypothesis=hypothesis[j - 1]))
            j -= 1
    selected = [x for x in reversed(operations) if x["referenceIndex"] >= first_scored_word]
    counts = {kind: sum(x["kind"] == kind for x in selected)
              for kind in ["hit", "substitution", "deletion", "insertion"]}
    words = n - first_scored_word
    errors = sum(counts[k] for k in ["substitution", "deletion", "insertion"])
    return dict(referenceWords=words, errors=errors, wer=errors / words,
                counts=counts, operations=selected)


def run(corpus_file, binary, model, output_directory):
    from whisper_normalizer.english import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    normalizer_version = version("whisper-normalizer")
    if normalizer_version != "0.1.15":
        raise ValueError("this evaluation requires whisper-normalizer==0.1.15")
    inventory = model / "inventory.json"
    inventory_sha = hashlib.sha256(inventory.read_bytes()).hexdigest()
    for item in json.loads(inventory.read_text()):
        if hashlib.sha256((model / item["file"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("model bundle differs from its inventory")
    metadata = json.loads((model / "metadata.json").read_text())
    corpus_bytes = corpus_file.read_bytes()
    corpus = json.loads(corpus_bytes)
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()
    output_directory.mkdir(parents=True, exist_ok=True)
    receipt = output_directory / "frozen-reference.json"
    identity = dict(corpusSha256=corpus_sha,
                    executableSha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    modelInventorySha256=inventory_sha,
                    startedAt=time.time(), normalizer=f"whisper-normalizer {normalizer_version} EnglishTextNormalizer")
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if any(previous[k] != identity[k] for k in ["corpusSha256", "executableSha256", "normalizer", "modelInventorySha256"]):
            raise ValueError("reference or executable changed since this run began")
    else:
        receipt.write_text(json.dumps(identity, indent=2) + "\n")
    rows = []
    rate = corpus["sampleRate"]
    for case in corpus["cases"]:
        if sorted(w["contextSeconds"] for w in case["windows"]) != [5, 15, 30]:
            raise ValueError("each case requires exactly 5, 15 and 30 seconds of context")
        endpoint = case["sourceEndSample"]
        cutoff = endpoint - corpus["scoredTailSeconds"] * rate
        tail = [w for w in case["referenceWords"]
                if w["startSample"] >= cutoff and w["endSample"] <= endpoint]
        tail_tokens = normalize(" ".join(w["text"] for w in tail)).split()
        if not tail_tokens:
            raise ValueError("empty scored reference")
        common_pcm = None
        for window in case["windows"]:
            seconds = window["contextSeconds"]
            if window["sourceEndSample"] != endpoint or window["sourceStartSample"] != endpoint - seconds * rate:
                raise ValueError("windows must share an endpoint and have exact context lengths")
            audio = corpus_file.parent / window["audio"]
            if hashlib.sha256(audio.read_bytes()).hexdigest() != window["sha256"]:
                raise ValueError("audio differs from the frozen corpus")
            with wave.open(str(audio), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (rate, 1, 2, seconds * rate):
                    raise ValueError("expected exact-length 16-bit mono PCM")
                wav.setpos(wav.getnframes() - corpus["scoredTailSeconds"] * rate)
                pcm = wav.readframes(corpus["scoredTailSeconds"] * rate)
            if common_pcm is not None and pcm != common_pcm:
                raise ValueError("the scored PCM differs between context lengths")
            common_pcm = pcm
            words = [w for w in case["referenceWords"]
                     if w["endSample"] > window["sourceStartSample"] and w["startSample"] < endpoint]
            reference = normalize(" ".join(w["text"] for w in words)).split()
            if reference[-len(tail_tokens):] != tail_tokens:
                raise ValueError("normalization crosses the scored boundary; inspect the reference")
            report = output_directory / f'{case["id"]}-{seconds}s.json'
            request_file = report.with_suffix(".request.json")
            request = dict(modelInventorySha256=inventory_sha, audioSha256=window["sha256"],
                           executableSha256=identity["executableSha256"], corpusSha256=corpus_sha,
                           contextSeconds=seconds)
            if report.exists():
                if not request_file.exists() or json.loads(request_file.read_text()) != request:
                    raise ValueError("existing report lacks its matching request receipt")
            if not report.exists():
                request_file.write_text(json.dumps(request, indent=2) + "\n")
                command = [str(binary), "--model", str(model), "--audio", str(audio),
                           "--seconds", str(seconds), "--runs", "1", "--encoder", "ane",
                           "--mlx-cache-mib", "128", "--output", str(report)]
                with report.with_suffix(".log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            measured = json.loads(report.read_text())
            if measured["audioSha256"] != window["sha256"] or measured["executableSha256"] != identity["executableSha256"]:
                raise ValueError("report provenance does not match this case")
            expected = dict(mode="earlybird", earlybirdEncoder="ane", earlybirdDevice="gpu",
                            guesses=0, feedSamples=1280, mlxCacheLimitBytes=128 * 1024 * 1024,
                            repository=metadata["repository"], revision=metadata["revision"])
            if any(measured.get(key) != value for key, value in expected.items()):
                raise ValueError("report uses a different inference configuration")
            if len(measured["measurements"]) != 1:
                raise ValueError("expected one deterministic measured pass after warmup")
            measurement = measured["measurements"][0]
            if measurement["audioSeconds"] != seconds:
                raise ValueError("report duration differs from its context window")
            hypothesis = normalize(measurement["text"]).split()
            score = score_tail(reference, hypothesis, len(reference) - len(tail_tokens))
            row = dict(case=case["id"], contextSeconds=seconds,
                       sourceEndSample=endpoint, scoredTailStartSample=cutoff,
                       tailReference=" ".join(tail_tokens), normalizedHypothesis=" ".join(hypothesis),
                       report=report.name, reportSha256=hashlib.sha256(report.read_bytes()).hexdigest(), **score)
            rows.append(row)
            print(case["id"], seconds, f'{score["errors"]}/{score["referenceWords"]}', flush=True)
    aggregate = []
    for seconds in sorted({r["contextSeconds"] for r in rows}):
        selected = [r for r in rows if r["contextSeconds"] == seconds]
        errors = sum(r["errors"] for r in selected)
        words = sum(r["referenceWords"] for r in selected)
        aggregate.append(dict(contextSeconds=seconds, errors=errors, referenceWords=words, wer=errors / words))
    result = dict(corpusSha256=corpus_sha, aggregate=aggregate, rows=rows)
    (output_directory / "tail-wer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["corpus", "binary", "model", "output-directory"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.corpus.resolve(), args.binary.resolve(), args.model.resolve(), args.output_directory.resolve())
