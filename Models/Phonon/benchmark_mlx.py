"""Unmodified Fermion MLX runtime, timed after warmup on explicit chunk plans."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import statistics
import time
import mlx.core as mx
import soundfile as sf
from fermion._speech.engine_phonon2 import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--audio',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runs',type=int,default=3)
    p.add_argument('--chunk-seconds',type=float,help='Omit for publisher default pause cuts')
    p.add_argument('--memory-library',type=Path,help='Public counters from Benchmarks/Phonon/MemoryProbe.m')
    a = p.parse_args()
    sampler = None
    if a.memory_library:
        from memory_mlx import MemorySampler
        sampler = MemorySampler(a.memory_library)
        sampler.set_phase('load')
    load_start = time.perf_counter()
    model = load(a.checkpoint,profile='five-value',backend='phonon2-five-value')
    mx.synchronize()
    load_seconds = time.perf_counter()-load_start
    if model.describe().get('levers_error'):
        raise RuntimeError(model.describe()['levers_error'])
    reports = []
    for path in a.audio:
        if sampler: sampler.set_phase('audio')
        pcm,rate = sf.read(path,dtype='float32')
        assert rate == 16000 and pcm.ndim == 1
        def run():
            if a.chunk_seconds is None:
                result = model.transcribe_array_detailed(pcm)
                return asdict(result)
            n = round(a.chunk_seconds*16000)
            texts = [model._decode_single(pcm[i:i+n],1.0)[0] for i in range(0,len(pcm),n)]
            return dict(text=' '.join(texts),chunks=texts)
        if sampler: sampler.set_phase('warmup')
        run()
        mx.synchronize()
        runs = []
        for i in range(a.runs):
            if sampler: sampler.set_phase(f'run_{i+1}')
            start = time.perf_counter()
            result = run()
            mx.synchronize()
            elapsed = time.perf_counter()-start
            result.update(seconds=elapsed,rtfx=len(pcm)/rate/elapsed)
            runs.append(result)
            print(f'{path.name} run {i+1}: {elapsed:.3f}s, {result["rtfx"]:.1f}x',flush=True)
        reports.append(dict(audio=path.name,audio_seconds=len(pcm)/rate,chunk_seconds=a.chunk_seconds,
            median_seconds=statistics.median(r['seconds'] for r in runs),runs=runs))
    memory = sampler.finish() if sampler else None
    a.output.write_text(json.dumps(dict(runtime=model.describe(),load_seconds=load_seconds,
        version=importlib.metadata.version('fermion-research'),
        mlx_version=importlib.metadata.version('mlx'),reports=reports,memory=memory),indent=2)+'\n')


if __name__ == '__main__': main()
