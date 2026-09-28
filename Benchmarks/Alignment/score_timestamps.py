"""Compare word boundaries with independent timestamp references.

Input is a private JSON list of cases with `reference` and `predictions` fields.
Each word has `text`, `start`, and `end` (seconds); predictions maps system names
to word lists. Keep these inputs outside the repository. Output contains only
aggregate counts and timing statistics, never recording identities or text.

Requires numpy and rapidfuzz. This measures lexical matches, not forced alignment
accuracy on words that ASR omitted or substituted. Coverage is reported alongside
boundary error, and the common-word comparison uses the same reference positions
for every system.
"""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from rapidfuzz.distance import Levenshtein


def normalize(text):
    return re.sub(r"[^\w']+", "", text.lower())


def validate(words):
    for word in words:
        assert isinstance(word['text'], str)
        assert math.isfinite(word['start']) and math.isfinite(word['end'])
        assert 0 <= word['start'] <= word['end']


def match(reference, hypothesis):
    validate(reference)
    validate(hypothesis)
    reference = [w for w in reference if normalize(w['text'])]
    hypothesis = [w for w in hypothesis if normalize(w['text'])]
    a = [normalize(w['text']) for w in reference]
    b = [normalize(w['text']) for w in hypothesis]
    pairs = {}
    for op, i, j, k, l in Levenshtein.opcodes(a, b):
        if op == 'equal':
            for ref_index, hyp_index in zip(range(i, j), range(k, l)):
                r, h = reference[ref_index], hypothesis[hyp_index]
                pairs[ref_index] = (h['start'] - r['start'], h['end'] - r['end'])
    return pairs, len(reference), len(hypothesis), Levenshtein.distance(a, b)


def boundary_metrics(seconds):
    if not seconds:
        return None
    values = np.asarray(seconds) * 1000
    absolute = np.abs(values)
    return {
        'mean_absolute_ms': float(absolute.mean()),
        'median_absolute_ms': float(np.median(absolute)),
        'p95_absolute_ms': float(np.quantile(absolute, 0.95)),
        'median_signed_ms': float(np.median(values)),
        'within_100_ms_fraction': float((absolute <= 100).mean()),
        'within_200_ms_fraction': float((absolute <= 200).mean()),
    }


def timing_metrics(pairs):
    return {
        'words': len(pairs),
        'start': boundary_metrics([p[0] for p in pairs]),
        'end': boundary_metrics([p[1] for p in pairs]),
        'both_boundaries_within_100_ms_fraction':
            sum(max(abs(a), abs(b)) <= 0.1 for a, b in pairs) / len(pairs) if pairs else None,
    }


def score(cases):
    assert cases, 'No cases provided'
    systems = set(cases[0]['predictions'])
    assert systems and all(set(c['predictions']) == systems for c in cases)
    all_pairs = {s: [] for s in systems}
    common_pairs = {s: [] for s in systems}
    counts = {s: dict(reference_words=0, hypothesis_words=0, word_errors=0) for s in systems}
    for case in cases:
        matches = {}
        for system in systems:
            pairs, ref_count, hyp_count, errors = match(case['reference'], case['predictions'][system])
            matches[system] = pairs
            all_pairs[system].extend(pairs.values())
            counts[system]['reference_words'] += ref_count
            counts[system]['hypothesis_words'] += hyp_count
            counts[system]['word_errors'] += errors
        common = set.intersection(*(set(p) for p in matches.values()))
        for system in systems:
            common_pairs[system].extend(matches[system][i] for i in sorted(common))
    return {
        'cases': len(cases),
        'scope': 'Boundary errors on lexically matched words; positive signed error means late. '
                 'Reference-transcript aligners receive the text, so their lexical coverage is not ASR accuracy.',
        'systems': {system: {
            **counts[system],
            'matched_reference_fraction': len(all_pairs[system]) / counts[system]['reference_words']
                if counts[system]['reference_words'] else None,
            'matched_words': timing_metrics(all_pairs[system]),
            'common_words': timing_metrics(common_pairs[system]),
        } for system in sorted(systems)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = score(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
