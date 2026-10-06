"""Independent pinned Transformers streaming correctness oracle (FP32 CPU).

Not an optimized performance reference. FluidAudio is measured separately and
is never used as the source of encoder semantics, weights or expected tokens.
"""
import argparse
import json
from pathlib import Path
import time
import soundfile as sf
import torch
from torch.nn import functional as F
from checkpoint import load, prompt_inputs


def transcribe(model, processor, repository, revision, audio, language, *, query_positions=14):
    assert query_positions in [1, 2, 7, 14], 'Use a model-native streaming context'
    source_prompt, _ = prompt_inputs(model, processor, language)
    pcm, sr = sf.read(audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    mel = processor(pcm, sampling_rate=sr, return_tensors='pt').input_features
    def chunks():
        cursor = 0; step = 0
        while cursor < mel.shape[1]:
            count = query_positions*8-7 if cursor == 0 else query_positions*8
            value = mel[:, cursor:cursor+count]
            if step % 50 == 0:
                print('Source streaming update', step, 'of approximately',
                    (mel.shape[1]+query_positions*8-1)//(query_positions*8), flush=True)
            yield F.pad(value, (0, 0, 0, count-value.shape[1]))
            cursor += count; step += 1
    begin = time.perf_counter()
    output = model.generate(input_features=chunks(), num_lookahead_tokens=query_positions-1,
        max_new_tokens=max(10000, mel.shape[1]*2), **source_prompt)
    elapsed = time.perf_counter()-begin
    ids = output.sequences[0].tolist(); durations = output.durations[0].tolist()
    frame = 0; tokens = []; token_frames = []
    for token, advance in zip(ids, durations):
        if token != model.config.blank_token_id:
            tokens.append(token); token_frames.append(frame)
        frame += advance
    text = processor.batch_decode(output.sequences, skip_special_tokens=True)[0]
    result = dict(repository=repository, revision=revision, language=language,
        backend='Transformers 5.16.0 FP32 CPU streaming generate, SDPA',
        samples=len(pcm), audio_seconds=len(pcm)/sr, chunk_milliseconds=query_positions*80, text=text,
        token_ids=tokens, token_frames=token_frames, encoder_frames=frame,
        diagnostic_elapsed_seconds=elapsed)
    print('Source complete', elapsed, text[:160], flush=True)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--audio', type=Path)
    inputs.add_argument('--cases', type=Path, help='JSON list with name, audio, language; output is a directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--language', default='auto')
    a = p.parse_args()
    torch.set_num_threads(2)
    model, processor, repository, revision = load(a.checkpoint)
    if a.cases:
        a.output.mkdir(parents=True, exist_ok=True)
        for case in json.loads(a.cases.read_text()):
            print('Source case',case['name'],flush=True)
            result = transcribe(model, processor, repository, revision, case['audio'], case['language'])
            (a.output/(case['name']+'.json')).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    else:
        result = transcribe(model, processor, repository, revision, a.audio, a.language)
        a.output.write_text(json.dumps(result, indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
