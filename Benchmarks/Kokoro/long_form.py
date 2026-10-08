"""Prepare one original-Misaki IPA plan and run a bounded-memory MLX control.

Weights, source transcript, plans and generated audio belong outside Git.
"""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import threading
import time


def prepare(args):
    from kokoro import KPipeline
    text = args.text.read_text()
    start = time.perf_counter()
    pipeline = KPipeline(repo_id='hexgrad/Kokoro-82M', lang_code='a', model=False)
    native = [dict(text=r.graphemes, phonemes=r.phonemes) for r in pipeline(text)]
    vocabulary = json.loads(args.vocabulary.read_text())['vocabulary']
    ignored = {}
    for row in native:
        for scalar in row['phonemes']:
            if scalar not in vocabulary: ignored[scalar] = ignored.get(scalar, 0)+1
        # KModel.forward filters symbols absent from its vocabulary. Make that
        # behavior explicit and identical for every runtime in this comparison.
        row['phonemes'] = ''.join(c for c in row['phonemes'] if c in vocabulary)
    chunks = []
    for index, row in enumerate(native):
        ps = row['phonemes']
        while ps:
            if len(ps) <= args.limit:
                part, ps = ps, ''
            else:
                pauses = [i+1 for i, c in enumerate(ps[:args.limit]) if c in ',.;:!?—…' and i >= args.limit//2]
                spaces = [i+1 for i, c in enumerate(ps[:args.limit]) if c.isspace()]
                cut = max(pauses or spaces or [0])
                if not cut:
                    raise ValueError('A phoneme word exceeds capacity; refusing to truncate or split it')
                part, ps = ps[:cut].strip(), ps[cut:].strip()
            if part:
                chunks.append(dict(phonemes=part, native_chunk=index))
    canonical = lambda values: ''.join(''.join(r['phonemes'].split()) for r in values)
    assert canonical(chunks) == canonical(native), 'Chunking changed phoneme coverage'
    report = dict(source='https://github.com/coder543/stt-bench-matrix/blob/main/samples/jfk_rice_16k.txt',
                  source_revision=args.source_revision, source_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest(),
                  source_words=len(text.split()), source_characters=len(text), voice='af_heart', speed=1,
                  g2p='original Kokoro/Misaki', g2p_seconds=time.perf_counter()-start,
                  kokoro_version=importlib.metadata.version('kokoro'), misaki_version=importlib.metadata.version('misaki'),
                  ignored_unsupported_symbols=ignored,
                  phoneme_limit=args.limit, chunks=chunks, native_chunks=native)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(f'{len(text.split())} words, {len(native)} original chunks, {len(chunks)} bounded chunks; '
          f'G2P + splitting {report["g2p_seconds"]:.3f}s', flush=True)


def mlx(args):
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.models.kokoro import Model, ModelConfig
    plan = json.loads(args.plan.read_text())
    rows = plan[args.chunk_set]
    old_cache_limit = mx.set_cache_limit(args.cache_limit_mib*1024**2)
    old_memory_limit = mx.set_memory_limit(args.memory_limit_mib*1024**2)
    memory_peaks, memory_lock, sampling_done = {}, threading.Lock(), threading.Event()
    helper = ctypes.CDLL(str(args.memory_helper)) if args.memory_helper else None
    if helper:
        helper.kokoro_task_memory.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        helper.kokoro_task_memory.restype = ctypes.c_int
    def memory():
        counters = dict(metal_active_bytes=mx.get_active_memory(), metal_cache_bytes=mx.get_cache_memory(),
                        metal_peak_bytes=mx.get_peak_memory())
        if helper:
            values = (ctypes.c_uint64*4)()
            if helper.kokoro_task_memory(values) == 0:
                counters.update(zip(['resident_bytes','phys_footprint_bytes','neural_nofootprint_bytes',
                                     'phys_footprint_plus_neural_bytes'], values))
        return counters
    def sample():
        while not sampling_done.is_set():
            with memory_lock:
                for k, v in memory().items(): memory_peaks[k] = max(v, memory_peaks.get(k, 0))
            sampling_done.wait(.02)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    model = Model(ModelConfig.from_dict(json.loads((args.model/'config.json').read_text())))
    model.load_weights(str(args.model/'model.safetensors'), strict=True)
    model.eval()
    mx.eval(model.parameters())
    pack = np.fromfile(args.voices/'af_heart.f32', dtype=np.float32).reshape(-1, 1, 256)
    preparation = time.perf_counter()-start
    def synth(phonemes, index):
        mx.random.seed(42+index)
        style = mx.array(pack[len(phonemes)-1]).astype(mx.float16)
        output = model(phonemes, style, return_output=True)
        pcm = np.array(output.audio).reshape(-1)
        mx.synchronize()
        if not np.isfinite(pcm).all() or not len(pcm): raise RuntimeError('Invalid MLX audio')
        return pcm, output.pred_dur.tolist()
    synth(rows[0]['phonemes'], 0)
    mx.clear_cache()
    records, total_samples, synthesis_seconds = [], 0, 0
    wave = str(args.output)+'.wav'
    start = time.perf_counter()
    try:
        with sf.SoundFile(wave, mode='w', samplerate=24000, channels=1, subtype='FLOAT') as file, \
                open(str(args.output)+'.progress.jsonl','w',buffering=1) as progress:
            for index, row in enumerate(rows):
                begin = time.perf_counter()
                pcm, durations = synth(row['phonemes'], index)
                elapsed = time.perf_counter()-begin
                synthesis_seconds += elapsed
                total_samples += len(pcm)
                file.write(pcm)
                records.append(dict(index=index, phonemes=row['phonemes'], seconds=elapsed,
                                    samples=len(pcm), token_durations=durations, memory_before_cache_clear=memory()))
                del pcm
                begin = time.perf_counter()
                # Match Model.generate: every finished segment releases cached
                # transient GPU buffers instead of retaining every past shape.
                mx.clear_cache()
                synthesis_seconds += time.perf_counter()-begin
                records[-1]['memory_after_cache_clear'] = memory()
                progress.write(json.dumps(records[-1])+'\n')
                if (index+1) % 10 == 0 or index+1 == len(rows):
                    print(f'MLX {index+1}/{len(rows)}, {total_samples/24000:.1f}s audio, {synthesis_seconds:.2f}s synthesis; '
                          f'active {mx.get_active_memory()/1024**2:.0f} MiB, cache {mx.get_cache_memory()/1024**2:.0f} MiB', flush=True)
    finally:
        sampling_done.set()
        sampler.join()
        wall = time.perf_counter()-start
        report = dict(runtime='mlx-audio', version=importlib.metadata.version('mlx-audio'),
                      mlx_version=importlib.metadata.version('mlx'), precision='fp16',
                      plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(), chunk_set=args.chunk_set,
                      completed=len(records) == len(rows), preparation_seconds=preparation,
                      synthesis_seconds=synthesis_seconds, wall_seconds_with_wav=wall,
                      audio_seconds=total_samples/24000, rtfx=(total_samples/24000)/synthesis_seconds,
                      chunks=records, waveform=wave,
                      cache_cleared_each_chunk=True, cache_limit_bytes=args.cache_limit_mib*1024**2,
                      memory_limit_bytes=args.memory_limit_mib*1024**2,
                      previous_cache_limit_bytes=old_cache_limit, previous_memory_limit_bytes=old_memory_limit,
                      sampled_peak_memory=memory_peaks,
                      memory=dict(maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  metal_active_bytes=mx.get_active_memory(), metal_peak_bytes=mx.get_peak_memory(),
                                  metal_cache_bytes=mx.get_cache_memory()))
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(f'MLX {report["audio_seconds"]:.1f}s audio in {synthesis_seconds:.2f}s ({report["rtfx"]:.1f}x)', flush=True)


def convert(args):
    import torch
    import mlx.core as mx
    from mlx_audio.tts.models.kokoro import Model, ModelConfig
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.checkpoint/'config.json').read_text())
    model = Model(ModelConfig.from_dict(config))
    checkpoint = torch.load(args.checkpoint/'kokoro-v1_0.pth', weights_only=True, map_location='cpu')
    weights = {(prefix+'.'+name).replace('.module.', '.'): mx.array(value.numpy())
               for prefix, group in checkpoint.items() for name, value in group.items()}
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    model.set_dtype(mx.float16)
    model.save_weights(str(args.output/'model.safetensors'))
    (args.output/'config.json').write_text(json.dumps(config))
    print('Converted original checkpoint to MLX FP16', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--text', type=Path, required=True)
    prep.add_argument('--source-revision', required=True)
    prep.add_argument('--vocabulary', type=Path, required=True)
    prep.add_argument('--limit', type=int, default=64)
    prep.add_argument('--output', type=Path, required=True)
    control = sub.add_parser('mlx')
    control.add_argument('--model', type=Path, required=True)
    control.add_argument('--voices', type=Path, required=True)
    control.add_argument('--plan', type=Path, required=True)
    control.add_argument('--chunk-set', choices=['chunks', 'native_chunks'], default='chunks')
    control.add_argument('--output', type=Path, required=True)
    control.add_argument('--cache-limit-mib', type=int, default=1024)
    control.add_argument('--memory-limit-mib', type=int, default=4096)
    control.add_argument('--memory-helper', type=Path)
    conversion = sub.add_parser('convert')
    conversion.add_argument('--checkpoint', type=Path, required=True)
    conversion.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    dict(prepare=prepare, mlx=mlx, convert=convert)[args.command](args)


if __name__ == '__main__': main()
