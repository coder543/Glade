"""Pinned FP32 reference on the exact chunk plan used by both native runtimes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import soundfile as sf
import torch
from transformers import GraniteSpeech5ForCTC, GraniteSpeech5FeatureExtractor
from tokenizers import Tokenizer

from export import REPOSITORY, REVISION, collapse


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--chunks', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = GraniteSpeech5ForCTC.from_pretrained(args.checkpoint, dtype=torch.float32, attn_implementation='eager').eval()
    extractor = GraniteSpeech5FeatureExtractor.from_pretrained(args.checkpoint)
    tokenizer = Tokenizer.from_file(str(args.checkpoint/'tokenizer.json'))
    chunks, total = [], 0
    with sf.SoundFile(args.audio) as audio:
        assert audio.samplerate == 16000 and audio.channels == 1
        for row in args.chunks.read_text().splitlines():
            start, count = map(int, row.split())
            assert start == total and start + count <= len(audio)
            audio.seek(start)
            pcm = audio.read(count, dtype='float32')
            before = time.perf_counter()
            inputs = extractor(pcm, sampling_rate=16000)
            logits = model(**inputs).logits
            frames = logits.argmax(-1).flatten().tolist()
            tokens = collapse(frames)
            text = tokenizer.decode(tokens)
            chunks.append(dict(start_sample=start, sample_count=count, token_ids=tokens, frame_ids=frames, text=text))
            total += count
            print(len(chunks), 'reference seconds', time.perf_counter()-before, text[:80], flush=True)
            del logits, inputs
        assert total == len(audio)
    report = dict(repository=REPOSITORY, revision=REVISION, dtype='float32', implementation=f'transformers {__import__("transformers").__version__} eager',
        audio_sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(), chunks=chunks,
        text=' '.join(c['text'] for c in chunks))
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
