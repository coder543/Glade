"""Score explicit native/reference runs and validate complete, timed output."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
from rapidfuzz.distance import Levenshtein
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer


def benchmark_normalize(text):
    text = re.sub(r'<[^>]+>|\[[^\]]+\]', ' ', text.lower())
    return ' '.join(re.sub(r"[^a-z0-9']+", ' ', text).split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--truth', type=Path, required=True)
    p.add_argument('--mlx', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    native, reference = [json.loads(path.read_text()) for path in [a.native,a.reference]]
    assert len(native['chunks']) == len(reference['chunks'])
    end = 0
    for chunk, source in zip(native['chunks'],reference['chunks']):
        assert chunk['start_sample'] == source['start_sample'] == end
        assert chunk['sample_count'] == source['sample_count'] > 0
        end += chunk['sample_count']
    for run in native['runs']:
        assert run['token_ids'] == native['runs'][0]['token_ids']
        assert abs(run['audio_seconds']-end/16000) < 1e-8
        for field in ['word_timings','token_timings']:
            assert len(run[field]) == len(native['chunks'])
            previous = -1
            for chunk,timings in zip(native['chunks'],run[field]):
                for item in timings:
                    start, stop = item['startSeconds'], item['endSeconds']
                    assert math.isfinite(start) and math.isfinite(stop)
                    assert 0 <= start <= stop <= chunk['sample_count']/16000+1e-6
                    absolute = chunk['start_sample']/16000+start
                    assert absolute+1e-6 >= previous
                    previous = absolute
    normalizers = dict(benchmark=benchmark_normalize,whisper=EnglishTextNormalizer({}))
    truth = {name:fn(a.truth.read_text()).split() for name,fn in normalizers.items()}
    def scores(text):
        return {name:dict(errors=Levenshtein.distance(words,normalizers[name](text).split()),
            reference_words=len(words),wer=Levenshtein.distance(words,normalizers[name](text).split())/len(words))
            for name,words in truth.items()}
    variants = {
        'Core AI':dict(seconds=statistics.median(r['inference_seconds'] for r in native['runs']),
            scores=scores(native['runs'][0]['text'])),
        'FP32 source, same cuts':dict(scores=scores(reference['text']))}
    for path in a.mlx:
        mlx = json.loads(path.read_text())
        row = next(r for r in mlx['reports'] if r['audio'] == Path(native['audio']).name)
        assert all(r['text'] == row['runs'][0]['text'] for r in row['runs'])
        label = 'MLX default cuts' if row['chunk_seconds'] is None else f'MLX {row["chunk_seconds"]:g}s cuts'
        variants[label] = dict(seconds=row['median_seconds'],scores=scores(row['runs'][0]['text']))
    for value in variants.values():
        if 'seconds' in value: value['rtfx'] = end/16000/value['seconds']
    different = [i for i,(actual,source) in enumerate(zip(native['runs'][0]['token_ids'],reference['chunks']))
        if actual != source['token_ids']]
    report = dict(audio=Path(native['audio']).name,audio_seconds=end/16000,variants=variants,
        native_vs_fp32_different_token_chunks=different,
        native_vs_fp32_normalized_word_edits={name:Levenshtein.distance(
            fn(native['runs'][0]['text']).split(),fn(reference['text']).split())
            for name,fn in normalizers.items()},
        native_vs_scalar_different_token_chunks=native['runs'][0]['different_from_separate_decoding_chunks'],
        validation='Complete contiguous audio; repeatable native tokens; finite, ordered word/token times within each chunk. Timing validation checks structure, not ground-truth alignment accuracy.',
        normalization='Word Levenshtein; benchmark removes punctuation except apostrophes; Whisper EnglishTextNormalizer uses an empty spelling mapping.',
        native=str(a.native),reference=str(a.reference),truth=str(a.truth))
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
