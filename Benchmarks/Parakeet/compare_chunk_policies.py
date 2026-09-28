"""Explicit, sequential model-backed comparison of fixed/Silero quality cuts.

Inputs are complete recordings with independent reference transcripts. Keep audio,
input manifests and generated reports outside the repository: they contain source
identities and transcripts. Requires rapidfuzz and transformers for WER scoring.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_normalize(text):
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"\[[^\]]+\]", " ", text)
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text).split())


def validate(report, entry, search, runs):
    chunks = report['chunks']
    end = 0
    for i, chunk in enumerate(chunks):
        assert chunk['start_sample'] == end
        assert 0 < chunk['sample_count'] <= 240 * 16000
        if i < len(chunks) - 1:
            assert chunk['sample_count'] >= (240 - search) * 16000
        end += chunk['sample_count']
    assert end == entry['samples']
    assert len(report['runs']) == runs
    for run in report['runs']:
        assert not run['different_from_separate_decoding_chunks']
        assert run['token_ids'] == report['runs'][0]['token_ids']
        assert run['text'] == report['runs'][0]['text']
        for field in ('word_timings', 'token_timings'):
            assert len(run[field]) == len(chunks)
            previous_start = -1
            for chunk, timings in zip(chunks, run[field]):
                for timing in timings:
                    a, b = timing['startSeconds'], timing['endSeconds']
                    assert math.isfinite(a) and math.isfinite(b)
                    assert 0 <= a <= b <= chunk['sample_count'] / 16000 + 1e-6
                    absolute_start = chunk['start_sample'] / 16000 + a
                    assert absolute_start + 1e-6 >= previous_start
                    previous_start = absolute_start


def aggregates(rows):
    result = []
    for version in ('v2', 'v3'):
        for policy in ('fixed', 'silero5', 'silero30'):
            chosen = [r for r in rows if r['version'] == version and r['policy'] == policy]
            if not chosen:
                continue
            scores = {}
            for normalizer in ('benchmark', 'whisper'):
                errors = sum(r['scores'][normalizer]['errors'] for r in chosen)
                words = sum(r['scores'][normalizer]['reference_words'] for r in chosen)
                scores[normalizer] = dict(errors=errors, reference_words=words, wer=errors / words)
            seconds = sum(r['inference_plus_planning_seconds'] for r in chosen)
            audio_seconds = sum(r['audio_seconds'] for r in chosen)
            result.append(dict(version=version, policy=policy, recordings=len(chosen),
                               scores=scores, audio_seconds=audio_seconds,
                               inference_plus_planning_seconds=seconds, rtfx=audio_seconds / seconds))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--releases', type=Path, required=True)
    p.add_argument('--vad', type=Path, required=True)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse verified completed cases; --runs applies to new cases.')
    args = p.parse_args()
    assert args.runs > 0
    from rapidfuzz.distance import Levenshtein
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    normalizers = dict(benchmark=benchmark_normalize, whisper=EnglishTextNormalizer({}))
    manifest = json.loads(args.manifest.read_text())
    for entry in manifest['entries']:
        assert digest(Path(entry['audio'])) == entry['audio_sha256']
        assert digest(Path(entry['reference'])) == entry['reference_sha256']
        assert entry['samples'] > 240 * 16000
    args.output.mkdir(parents=True, exist_ok=True)
    models = {version: args.releases / f'parakeet-{version}' / 'quality' for version in ('v2', 'v3')}
    report = dict(
        dataset=manifest, manifest_sha256=digest(args.manifest),
        benchmark_sha256=digest(args.executable),
        model_manifest_sha256={v: digest(path / 'SHA256.json') for v, path in models.items()},
        requested_runs_for_new_cases=args.runs,
        design='Each whole recording: V2 then V3; policy order rotates by recording index. All model invocations sequential. Existing quality assets, CPU decoder, batch four, encoder concurrency four. Independent-chunk warmup followed by measured runs.',
        timing_scope='Median inference plus one measured WAV-reading/VAD/planning pass, excluding VAD preparation. Sum of separately timed phases, not repeated whole-file timing. ASR/VAD preparation, warmup, output serialization and process launch excluded.',
        normalization='Benchmark: lowercase, remove angle/square-bracket annotations, remove non-ASCII punctuation except apostrophes. Whisper: EnglishTextNormalizer with empty spelling mapping. Word-level Levenshtein distance. Aggregate WER is weighted by reference-word count.',
        validation='All samples preserved once, no overlaps; shortening bounded by policy; stable tokens/text, separate decode parity, finite ordered word/token timestamps within chunk bounds. Thermal states retained individually.',
        results=[], aggregates=[])
    rows = report['results']
    prior_path = args.output / 'summary.json'
    if args.resume and prior_path.exists():
        prior = json.loads(prior_path.read_text())
        for key in ('manifest_sha256', 'benchmark_sha256', 'model_manifest_sha256'):
            assert prior[key] == report[key], f'Cannot resume with changed {key}'
    policies = [('fixed', 0), ('silero5', 5), ('silero30', 30)]
    total = len(manifest['entries']) * 6
    for entry_index, entry in enumerate(manifest['entries']):
        reference = Path(entry['reference']).read_text()
        normalized_references = {name: clean(reference).split() for name, clean in normalizers.items()}
        order = policies[entry_index % 3:] + policies[:entry_index % 3]
        for version, bundle in models.items():
            for policy, search in order:
                stem = f"{entry['id']}-{version}-{policy}"
                destination = args.output / (stem + '.json')
                command = [str(args.executable), '--model', str(bundle), '--audio', entry['audio'],
                           '--output', str(destination), '--runs', str(args.runs), '--profile',
                           '--chunk-seconds', '240', '--chunk-policy', 'fixed' if not search else 'silero',
                           '--decoder', 'cpu', '--batch', '4', '--encoder-concurrency', '4',
                           '--chunks', str(args.output / (stem + '-chunks.txt'))]
                if search:
                    command += ['--boundary-search-seconds', str(search), '--vad', str(args.vad)]
                reused = args.score_only or (args.resume and destination.exists())
                if not reused:
                    assert not destination.exists(), f'Refusing to overwrite {destination}'
                    print(f'START {len(rows)+1}/{total} {stem}', flush=True)
                    (args.output / (stem + '-invocation.json')).write_text(json.dumps(command, indent=2) + '\n')
                    with (args.output / (stem + '.log')).open('w') as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                data = json.loads(destination.read_text())
                assert Path(data['audio']) == Path(entry['audio'])
                assert Path(data['model']) == bundle
                assert data['chunk_policy'] == ('silero' if search else 'fixed')
                assert data['boundary_search_seconds'] == (search if search else None)
                validate(data, entry, search, len(data['runs']) if reused else args.runs)
                text = data['runs'][0]['text']
                scores = {}
                for name, clean in normalizers.items():
                    reference_words = normalized_references[name]
                    assert reference_words
                    errors = Levenshtein.distance(reference_words, clean(text).split())
                    scores[name] = dict(errors=errors, reference_words=len(reference_words), wer=errors / len(reference_words))
                median = statistics.median(r['inference_seconds'] for r in data['runs'])
                planning = data['planning_seconds'] - data['vad_preparation_seconds']
                rows.append(dict(
                    id=entry['id'], corpus=entry['corpus'], title=entry['title'], version=version, policy=policy,
                    measured_runs=len(data['runs']),
                    audio_seconds=entry['seconds'], scores=scores, chunks=data['chunks'],
                    report_sha256=digest(destination), transcript_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    inference_seconds=[r['inference_seconds'] for r in data['runs']],
                    median_inference_seconds=median, planning_seconds=planning,
                    vad_analysis_seconds=data['vad_analysis_seconds'], vad_preparation_seconds=data['vad_preparation_seconds'],
                    asr_preparation_seconds=data['preparation_seconds'],
                    inference_plus_planning_seconds=median + planning,
                    thermal_start_end=[[r['thermal_start'], r['thermal_end']] for r in data['runs']],
                    peak_client_plus_neural_nofootprint_bytes=max(r['sampled_peak_bytes']['client_plus_neural_nofootprint'] for r in data['runs']),
                    stable=True, separate_decode_matches=True, valid_timestamps=True))
                report['aggregates'] = aggregates(rows)
                report['complete'] = len(rows) == total
                (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
                print(f"DONE {len(rows)}/{total} {stem}: {len(data['chunks'])} chunks; "
                      f"WER {scores['whisper']['errors']}/{scores['whisper']['reference_words']} "
                      f"({scores['whisper']['wer']:.2%}); inference {median:.3f}s + planning {planning:.3f}s", flush=True)
    print('COMPLETE', json.dumps(report['aggregates']), flush=True)


if __name__ == '__main__':
    main()
