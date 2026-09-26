"""Validate native benchmark alignments without assuming evenly spaced words."""
import argparse
import json
import math
from pathlib import Path


def validate(path):
    report = json.loads(path.read_text())
    chunks = report['chunks']
    results = []
    for run in report['runs']:
        tokens, words = run['token_timings'], run['word_timings']
        assert len(chunks) == len(tokens) == len(words) == len(run['token_ids'])
        for index, (chunk, token_spans, word_spans) in enumerate(zip(chunks, tokens, words)):
            duration = chunk['sample_count']/16000
            assert [span['tokenID'] for span in token_spans] == run['token_ids'][index]
            for spans in [token_spans, word_spans]:
                previous = -1
                for span in spans:
                    start, end = span['startSeconds'], span['endSeconds']
                    assert math.isfinite(start) and math.isfinite(end)
                    assert 0 <= start <= end <= duration and start >= previous, (path, index, span)
                    previous = start
            assert all(span['text'].strip() for span in word_spans)
        text = ' '.join(span['text'] for spans in words for span in spans)
        assert text.split() == run['text'].split(), path
        results.append(dict(words=sum(map(len, words)), tokens=sum(map(len, tokens)),
                            chunk_count=len(chunks), audio_seconds=run['audio_seconds']))
    assert all(run['token_timings'] == report['runs'][0]['token_timings']
               and run['word_timings'] == report['runs'][0]['word_timings'] for run in report['runs'])
    return dict(report=str(path), runs=results, stable=True,
                note='Native acoustic spans, bounded and ordered within each chunk. Word grouping preserves transcript text. This does not measure human boundary accuracy.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = [validate(path) for path in a.reports]
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
