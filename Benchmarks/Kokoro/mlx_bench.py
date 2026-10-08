"""MLX-Audio control using original Kokoro weights converted once to FP16.

Offline conversion uses Model.sanitize on the original checkpoint (strip .module
prefixes), then Model.set_dtype(float16) and save_weights(model.safetensors).
This harness does not download weights or include G2P in the timed region.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import resource
import statistics
import time
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.models.kokoro import Model, ModelConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--fixture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runs', type=int, default=5)
    args = p.parse_args()
    reference = json.loads((args.fixture/'reference.json').read_text())
    phonemes = reference['phonemes']
    start = time.perf_counter()
    model = Model(ModelConfig.from_dict(json.loads((args.model/'config.json').read_text())))
    model.load_weights(str(args.model/'model.safetensors'), strict=True)
    model.eval()
    mx.eval(model.parameters())
    style = mx.array(np.fromfile(args.fixture/'af_heart.f32', dtype=np.float32)
        .reshape(-1, 1, 256)[len(phonemes)-1]).astype(mx.float16)
    load = time.perf_counter()-start
    mx.random.seed(42)
    result = model(phonemes, style, return_output=True)
    times = []
    for _ in range(args.runs):
        mx.random.seed(42)
        start = time.perf_counter()
        result = model(phonemes, style, return_output=True)
        audio = np.array(result.audio).reshape(-1)
        mx.synchronize()
        times.append(time.perf_counter()-start)
    if not np.isfinite(audio).all(): raise RuntimeError('Nonfinite MLX output')
    sf.write(str(args.output)+'.wav', audio, 24000, subtype='FLOAT')
    duration = len(audio)/24000
    args.output.write_text(json.dumps(dict(runtime='mlx-audio', version=importlib.metadata.version('mlx-audio'),
        mlx_version=importlib.metadata.version('mlx'), precision='fp16', load_seconds=load,
        seconds=times, median_seconds=statistics.median(times), audio_seconds=duration,
        rtfx=duration/statistics.median(times), phonemes=phonemes, token_durations=result.pred_dur.tolist(),
        memory=dict(maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    metal_active_bytes=mx.get_active_memory(), metal_peak_bytes=mx.get_peak_memory(),
                    metal_cache_bytes=mx.get_cache_memory())),indent=2)+'\n')
    print(f'{duration:.3f}s audio, median {statistics.median(times):.3f}s, {duration/statistics.median(times):.1f}x',flush=True)


if __name__ == '__main__': main()
