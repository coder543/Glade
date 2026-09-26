"""Compare saved, identically chunked runs without invoking either model."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Granite'))
from evaluate import word_errors
from score_reference import normalize, SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--results', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    normalizers = {'benchmark': normalize, 'whisper': EnglishTextNormalizer({})}
    reference = args.reference.read_text()
    records = []
    for path in args.results:
        if path.suffix == '.jsonl':
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            runs = [row for row in rows if 'text' in row]
        else:
            data = json.loads(path.read_text())
            runs = data.get('runs', [data])
        texts = {run['text'] for run in runs}
        assert len(texts) == 1, f'Non-deterministic transcript: {path}'
        hypothesis = next(iter(texts))
        scores = {}
        for name, clean in normalizers.items():
            words = clean(reference).split()
            errors = word_errors(words, clean(hypothesis).split())
            scores[name] = dict(errors=errors, reference_words=len(words), wer=errors/len(words))
        times = [r['inference_seconds'] for r in runs if 'inference_seconds' in r]
        record = dict(result=path.name, scores=scores, runs=len(runs))
        if times:
            record['median_seconds'] = statistics.median(times)
            record['rtfx'] = runs[0]['audio_seconds'] / record['median_seconds']
        records.append(record)
        print(json.dumps(record), flush=True)
    args.output.write_text(json.dumps(dict(reference_source=SOURCE,
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        note='Limited JFK accuracy check. Primary normalization follows stt-bench-matrix; Whisper additionally normalizes numbers and spelling.',
        results=records), indent=2)+'\n')


if __name__ == '__main__':
    main()
