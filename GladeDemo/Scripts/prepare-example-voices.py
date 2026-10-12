#!/usr/bin/env python3
"""Encode bundled reference samples using each model's original FP32 codec."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from safetensors import safe_open
from transformers import AutoConfig, AutoModel


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', required=True, choices=['mossLocal', 'mossNano'])
    parser.add_argument('--codec', required=True, type=Path)
    parser.add_argument('--codec-revision', required=True)
    args = parser.parse_args()
    if len(args.codec_revision) != 40 or any(c not in '0123456789abcdef' for c in args.codec_revision):
        parser.error('Use the exact upstream codec revision')
    torch.set_num_threads(4)
    nano = args.family == 'mossNano'
    books, schema, maximum_seconds = (16, 3, 20) if nano else (12, 2, 600)
    resources = Path(__file__).resolve().parents[2] / 'GladeTools/Sources/GladeTools/Resources/Voices'
    voices = json.loads((resources / 'examples.json').read_text())
    config = AutoConfig.from_pretrained(args.codec, trust_remote_code=True)
    config.attention_implementation = 'sdpa'
    config.compute_dtype = 'fp32'
    # Meta construction avoids allocating the waveform decoder or a second
    # initialized copy of the encoder. Only native encoder/quantizer weights
    # are materialized; all encoding still uses the upstream implementation.
    with torch.device('meta'):
        codec = AutoModel.from_config(config, trust_remote_code=True)
    codec.decoder = torch.nn.ModuleList()
    index = json.loads((args.codec / 'model.safetensors.index.json').read_text())['weight_map']
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(str(args.codec / shard), framework='pt') as source:
            for name in source.keys():
                if name.startswith(('encoder.', 'quantizer.')):
                    value = source.get_tensor(name)
                    if value.dtype != torch.float32:
                        raise ValueError(f'Expected original FP32 tensor: {name}')
                    state[name] = value
    codec.load_state_dict(state, strict=True, assign=True)
    del state
    codec.eval()
    for voice in voices:
        audio = resources / voice['audioFile']
        values, rate = sf.read(audio, dtype='float32', always_2d=True)
        seconds = len(values) / rate
        if not 0.08 <= seconds <= maximum_seconds:
            raise ValueError(f'Invalid reference duration: {audio}')
        waveform = torch.from_numpy(values.T.copy())
        if rate != 48000:
            waveform = torchaudio.functional.resample(waveform, rate, 48000)
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        if waveform.shape[0] != 2 or not torch.isfinite(waveform).all():
            raise ValueError(f'Expected finite mono or stereo audio: {audio}')
        if not nano:
            energy = np.mean(waveform.numpy().astype(np.float64) ** 2)
            gain = 10 ** (np.clip(-20 - 10 * np.log10(energy + 1e-9), -3, 3) / 20)
            waveform *= float(gain)
        output = codec.encode(waveform[None], num_quantizers=books, chunk_duration=1.28)
        codes = output.audio_codes[:, 0].T.contiguous()
        if codes.shape[1] != books or not torch.all((codes >= 0) & (codes < 1024)):
            raise ValueError('Unexpected native reference code layout')
        filename = audio.stem + ('.nano.codes.json' if nano else '.local.codes.json')
        payload = dict(schemaVersion=schema, audioFingerprint=hashlib.sha256(audio.read_bytes()).hexdigest(),
                       codecRevision=args.codec_revision, audioSeconds=seconds,
                       codes=codes.flatten().tolist())
        (resources / filename).write_text(json.dumps(payload, separators=(',', ':')) + '\n')
        print(f'Encoded {voice["name"]}: {len(codes)} frames, {books} codebooks', flush=True)


if __name__ == '__main__':
    main()
