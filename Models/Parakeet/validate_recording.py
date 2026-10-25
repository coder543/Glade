"""FP32 checkpoint reference on a frozen, contiguous benchmark chunk plan."""
import argparse
import json
import time
from pathlib import Path
import soundfile as sf
import numpy as np
import torch
from reference import load, features, encode, decode, vocabulary, identity


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--in-memory-checkpoint', action='store_true',
        help='Read weights into RAM instead of memory-mapping a network checkpoint')
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--chunks', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    model, weights = load(a.checkpoint, memory_map=not a.in_memory_checkpoint)
    sp = vocabulary(a.checkpoint)
    pcm, rate = sf.read(a.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    plan = [tuple(map(int, line.split())) for line in a.chunks.read_text().splitlines()]
    end = 0
    for start, count in plan:
        assert start == end and count >= 320 and start+count <= len(pcm)
        end += count
    assert end == len(pcm)
    records = []
    for index, (start, count) in enumerate(plan):
        begin = time.perf_counter()
        utterance = pcm[start:start+count]
        leading = getattr(model, 'leading_silence_samples', 0)
        if leading:
            utterance = np.concatenate([np.zeros(leading, np.float32), utterance])
        mel, mask = features(utterance, weights)
        encoded = encode(model, mel, mask)
        assert torch.isfinite(encoded).all()
        ids, times, durations = decode(model, encoded, return_durations=True)
        record = dict(start_sample=start, sample_count=count, token_ids=ids,
                      token_frames=times, token_durations=durations, text=sp.decode(ids), seconds=time.perf_counter()-begin)
        records.append(record)
        print(f'{index+1}/{len(plan)}: {record["seconds"]:.3f}s {record["text"]}', flush=True)
    report = dict(backend='FP32 checkpoint reference, CPU', repository=identity(model)[0], revision=identity(model)[1],
                  audio=str(a.audio), chunk_plan=str(a.chunks), chunks=records,
                  leading_silence_samples=getattr(model, 'leading_silence_samples', 0),
                  text=' '.join(r['text'] for r in records),
                  note='Accuracy oracle; not an optimized reference timing benchmark.')
    a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
