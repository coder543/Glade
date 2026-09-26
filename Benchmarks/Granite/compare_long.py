"""Compare long-file experiments to a published, unverified speech transcript."""
import argparse
import difflib
import json
from pathlib import Path
import statistics

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import save_json
from evaluate import word_errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reference = json.loads(args.reference.read_text())
    normalize = EnglishTextNormalizer({})
    words = normalize(reference["text"]).split()
    records = []
    for path in args.results:
        result = json.loads(path.read_text())
        runs = result.get("runs", [result])
        record = dict(path=str(path), reference_words=len(words), runs=[])
        for index, run in enumerate(runs):
            actual = normalize(run["text"]).split()
            errors = word_errors(words, actual)
            item = dict(word_distance=errors, distance_fraction=errors/len(words), words=len(actual), seconds=run.get("seconds"))
            if index == 0:
                differences = []
                for tag, a, b, c, d in difflib.SequenceMatcher(a=words, b=actual, autojunk=False).get_opcodes():
                    if tag != "equal":
                        differences.append(dict(reference=" ".join(words[a:b]), hypothesis=" ".join(actual[c:d]),
                                                context_before=" ".join(words[max(0, a-5):a])))
                item["differences"] = differences
            record["runs"].append(item)
        times = [r["seconds"] for r in record["runs"] if r["seconds"] is not None]
        if times:
            record["median_seconds"] = statistics.median(times)
            if result.get("audio_seconds"):
                record["realtime_multiple"] = result["audio_seconds"] / record["median_seconds"]
        records.append(record)
        print(path.name, {k:v for k,v in record.items() if k != "runs"},
              [{k:v for k,v in r.items() if k != "differences"} for r in record["runs"]])
    save_json(args.output, dict(reference=reference["source"],
        caveat="Published speech is not manually verified against this WAV. Word distance is a comparison aid, not a validated WER.",
        normalization="Whisper EnglishTextNormalizer, empty spelling mapping", results=records))


if __name__ == "__main__":
    main()
