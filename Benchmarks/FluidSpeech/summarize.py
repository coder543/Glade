"""Score retained complete transcripts without invoking a speech model."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--reports', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a fresh output')
    versions = {name: importlib.metadata.version(name) for name in ['whisper-normalizer', 'jiwer']}
    if versions != {'whisper-normalizer': '0.1.15', 'jiwer': '4.0.0'}:
        parser.error('qualification requires whisper-normalizer 0.1.15 and jiwer 4.0.0')
    normalize = EnglishTextNormalizer()
    reference = normalize(args.reference.read_text())
    cases = []
    for path in args.reports:
        report = json.loads(path.read_text())
        rows = report.get('runs', report.get('samples'))
        if not rows or len({row['text'] for row in rows}) != 1:
            raise ValueError('missing or unstable transcript: ' + path.name)
        score = jiwer.process_words(reference, normalize(rows[0]['text']))
        seconds = [row.get('inference_seconds', row.get('seconds')) for row in rows]
        duration = rows[0].get('audio_seconds', rows[0].get('audioSeconds'))
        record = dict(report=path.name, reportSha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      seconds=seconds, medianSeconds=statistics.median(seconds),
                      rtfx=duration / statistics.median(seconds), audioSeconds=duration,
                      chunkCount=len(report['chunks']) if 'chunks' in report else report['chunkCount'],
                      wer=score.wer, referenceWords=len(reference.split()),
                      substitutions=score.substitutions, deletions=score.deletions, insertions=score.insertions,
                      preparationSeconds=report.get('preparation_seconds', report.get('preparationSeconds')))
        cases.append(record)
        print(f'{path.stem}: {record["rtfx"]:.1f}×, WER {100 * score.wer:.2f}% '
              f'({score.substitutions}+{score.deletions}+{score.insertions})', flush=True)
    args.output.write_text(json.dumps(dict(
        referenceSha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        normalizer='whisper_normalizer.english.EnglishTextNormalizer ' + versions['whisper-normalizer'],
        scorer='jiwer.process_words ' + versions['jiwer'], results=cases), indent=2) + '\n')


if __name__ == '__main__':
    main()
