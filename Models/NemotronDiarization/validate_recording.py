"""Independent streaming oracle for complete recordings and multispeaker cases."""
import argparse
import json
from pathlib import Path
import time

import soundfile as sf
import torch

from reference import load, audio_chunks, REPOSITORY, REVISION, TRANSFORMERS_COMMIT, PROFILES


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--save-features', action='store_true')
    args = parser.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(2)
    model, processor = load(args.checkpoint, args.profile)
    pcm, sr = sf.read(args.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    cache = None; outputs = []; steps = []; features = []
    start = time.perf_counter()
    for index, inputs in enumerate(audio_chunks(processor, pcm)):
        out = model(**inputs, speaker_cache=cache)
        cache = out.speaker_cache
        assert torch.isfinite(out.logits).all()
        outputs.append(out.logits)
        if args.save_features:
            features.append(inputs.input_features[:, :out.logits.shape[1]])
        steps.append(dict(frames=out.logits.shape[1], cache_frames=cache.num_cache_frames if cache else 0,
            fifo_frames=cache.num_fifo_frames if cache else 0, compressed=cache.is_compressed if cache else False))
        if index % 20 == 0:
            print('Source', args.profile, index, 'elapsed', round(time.perf_counter()-start, 2), flush=True)
    logits = torch.cat(outputs, 1)
    logits.sigmoid().numpy().tofile(args.output.with_suffix('.probabilities.f32'))
    if features:
        torch.cat(features, 1).numpy().tofile(args.output.with_suffix('.mel.f32'))
    result = dict(repository=REPOSITORY, revision=REVISION, transformers_commit=TRANSFORMERS_COMMIT,
        profile=args.profile, samples=len(pcm), frames=logits.shape[1], steps=steps,
        segments=processor.extract_speaker_dict(logits), source_processing_seconds=time.perf_counter()-start,
        note='Independent FP32 source correctness oracle; CPU execution is not the FluidAudio speed baseline.')
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print('Saved', args.output, 'frames', logits.shape[1], flush=True)


if __name__ == '__main__':
    main()
