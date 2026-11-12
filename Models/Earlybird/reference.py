"""Explicit upstream CPU streaming control; preserves every 80 ms update.

Run only as a real-model benchmark. The published MIT wrapper is loaded from
the pinned checkpoint directory, never imported into the native runtime.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', default='5,15,30,60')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--guesses', type=int, choices=[0, 2], default=0)
    p.add_argument('--snapshot', type=Path)
    a = p.parse_args()
    assert not a.output.exists() and a.runs > 0 and a.threads > 0
    spec = importlib.util.spec_from_file_location('earlybird_upstream', a.checkpoint / 'earlybird.py')
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    started = time.perf_counter()
    model = module.Earlybird.from_pretrained(str(a.checkpoint), threads=a.threads)
    preparation = time.perf_counter() - started
    audio = module.load_audio(str(a.audio))
    measurements = []
    for duration in map(float, a.seconds.split(',')):
        count = round(duration * module.SR)
        assert 0 < duration <= 81 and count <= len(audio)
        for run in range(a.runs + 1):
            stream = model.stream(guess=a.guesses)
            updates, steps = [], []
            begin = time.perf_counter()
            for start in range(0, count, module.STEP):
                step = time.perf_counter()
                chunk = audio[start:min(start + module.STEP, count)]
                values = stream.feed(chunk)
                elapsed = time.perf_counter() - step
                steps.append(dict(audioSeconds=(start + len(chunk)) / module.SR, seconds=elapsed))
                for u in values:
                    updates.append(dict(audioSeconds=u.time, text=u.text, tokenIDs=list(stream.hyp),
                                        tokenProbabilities=list(stream.probs)))
            last = stream.finish()
            elapsed = time.perf_counter() - begin
            if not updates or updates[-1]['audioSeconds'] != last.time:
                updates.append(dict(audioSeconds=last.time, text=last.text, tokenIDs=list(stream.hyp),
                                    tokenProbabilities=list(stream.probs)))
            if run:
                measurements.append(dict(audioSeconds=duration, seconds=elapsed, rtfx=duration / elapsed,
                                         run=run, steps=steps, updates=updates))
                print(f'{duration:g}s pass{run}: {elapsed:.3f}s {duration / elapsed:.2f}x {last.text}', flush=True)
    import torch, transformers
    if a.snapshot:
        from safetensors.torch import save_file
        tensors = {f'fin_{i}': x.contiguous() for i, x in enumerate(stream.fin)}
        tensors.update(conv0=stream.c0.transpose(1, 2).contiguous(), conv1=stream.c1.transpose(1, 2).contiguous())
        with torch.no_grad():
            _, provisional = stream._encode(torch.zeros(1, 0, 320))
            cross = stream.cross
            if provisional.shape[1]:
                tail = stream._cross_kv(provisional, stream.fin[-1].shape[1])
                cross = [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(cross, tail)]
            for i, (k, v) in enumerate(cross):
                tensors[f'cross_k_{i}'] = k.contiguous(); tensors[f'cross_v_{i}'] = v.contiguous()
            tensors['decoder_logits'] = stream._dec([stream.bos] + stream.hyp, 0, [None] * 6, cross).contiguous()
        save_file(tensors, str(a.snapshot))
    result = dict(runtime='upstream PyTorch CPU', torch=torch.__version__, transformers=transformers.__version__,
                  python=platform.python_version(), threads=a.threads, guesses=a.guesses,
                  preparationSeconds=preparation,
                  audioSha256=hashlib.sha256(a.audio.read_bytes()).hexdigest(),
                  sourceSha256=hashlib.sha256((a.checkpoint / 'earlybird.py').read_bytes()).hexdigest(),
                  weightsSha256=hashlib.sha256((a.checkpoint / 'earlybird.safetensors').read_bytes()).hexdigest(),
                  measurements=measurements)
    a.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
