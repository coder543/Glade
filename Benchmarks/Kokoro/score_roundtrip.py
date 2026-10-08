"""Cohere ASR round-trip WER for explicitly generated Kokoro audio.

This is an intelligibility/coverage proxy, not a TTS perceptual-quality metric.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import re


def alignment(reference, hypothesis):
    width = len(hypothesis)+1
    table = [array('H', range(width))]
    for i, ref in enumerate(reference, 1):
        row = array('H', [i])
        previous = table[-1]
        for j, hyp in enumerate(hypothesis, 1):
            row.append(min(row[-1]+1, previous[j]+1, previous[j-1]+(ref != hyp)))
        table.append(row)
    i, j = len(reference), len(hypothesis)
    edits, counts = [], dict(substitutions=0, deletions=0, insertions=0)
    while i or j:
        if i and j and table[i][j] == table[i-1][j-1]+(reference[i-1] != hypothesis[j-1]):
            if reference[i-1] != hypothesis[j-1]:
                counts['substitutions'] += 1
                edits.append(dict(kind='substitution', reference_index=i-1, reference=reference[i-1], hypothesis=hypothesis[j-1]))
            i, j = i-1, j-1
        elif i and table[i][j] == table[i-1][j]+1:
            counts['deletions'] += 1
            edits.append(dict(kind='deletion', reference_index=i-1, reference=reference[i-1]))
            i -= 1
        else:
            counts['insertions'] += 1
            edits.append(dict(kind='insertion', reference_index=i, hypothesis=hypothesis[j-1]))
            j -= 1
    edits.reverse()
    errors = sum(counts.values())
    assert errors == table[-1][-1]
    return dict(errors=errors, reference_words=len(reference), hypothesis_words=len(hypothesis),
                wer=errors/max(1,len(reference)), **counts, edits=edits)


def benchmark_normalize(text):
    text = re.sub(r'<[^>]+>', ' ', text.lower())
    text = re.sub(r'\[[^\]]+\]', ' ', text)
    return ' '.join(re.sub(r"[^a-z0-9']+", ' ', text).split())


def main():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--results', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cohere-revision', required=True)
    args = p.parse_args()
    text = args.reference.read_text()
    whisper = EnglishTextNormalizer({})
    records = []
    for path in args.results:
        result = json.loads(path.read_text())
        hypothesis = result['runs'][0]['text']
        scores = {name: alignment(normalize(text).split(), normalize(hypothesis).split())
                  for name, normalize in [('whisper_english',whisper),('benchmark',benchmark_normalize)]}
        records.append(dict(result=path.name, text=hypothesis, scores=scores))
        score = scores['whisper_english']
        print(f'{path.name}: {score["errors"]}/{score["reference_words"]} = {100*score["wer"]:.2f}% normalized WER', flush=True)
    report = dict(reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  recognizer='coder543/cohere-transcribe-coreai', cohere_revision=args.cohere_revision,
                  normalization='Whisper EnglishTextNormalizer reconciles spoken numbers; benchmark normalization also reported',
                  interpretation='ASR round-trip error includes recognizer mistakes and frontend pronunciation errors; it is not MOS',
                  results=records)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__': main()
