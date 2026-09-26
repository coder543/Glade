"""Validate one real full-context block before compiling a five-minute encoder.

Uses the fixed-width original sinusoidal basis, retaining every frequency and
all query/key pairs. No local-attention substitution or context chunking.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, features
from ane import Encoder, compress


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=3776)
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--split-glu', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    model, state = load(a.checkpoint)
    pcm, rate = sf.read(a.audio, dtype='float32', frames=round(a.seconds*16000))
    assert rate == 16000 and pcm.ndim == 1
    mel, mask = features(pcm, state)
    x = mel.unsqueeze(1)
    for layer in model.encoder.subsampling.layers:
        x = layer(x)
    x = model.encoder.subsampling.linear(x.transpose(1, 2).flatten(2))
    active = (int(mask.sum())+7)//8
    assert x.shape[1] <= a.frames
    hidden = torch.zeros(1, 1024, 1, a.frames)
    hidden[..., :x.shape[1]] = x.transpose(1, 2).unsqueeze(2)
    # The independent oracle starts from exactly the FP16 input supplied to ANE.
    hidden = hidden.half().float()
    valid = torch.zeros(1, 1, 1, a.frames)
    valid[..., :active] = 1
    input_bsc = hidden.squeeze(2).transpose(1, 2)
    full_mask = valid[:, 0, 0].bool()
    full_mask = full_mask[:, None, :, None] & full_mask[:, None, None, :]
    expected = model.encoder.layers[0](input_bsc, attention_mask=full_mask,
        position_embeddings=model.encoder.encode_positions(input_bsc)).transpose(1, 2).unsqueeze(2)
    module = Encoder(model, a.frames, stop=1, relative_attention='sinusoidal', split_glu=a.split_glu).eval()
    actual = module(hidden, valid)
    error = float(torch.linalg.vector_norm((actual-expected)[..., :active]) /
                  torch.linalg.vector_norm(expected[..., :active]))
    maximum = float((actual-expected)[..., :active].abs().max())
    assert torch.isfinite(actual).all() and error < 1e-4, (error, maximum)
    print('FP32 source parity', error, 'max', maximum, flush=True)
    expected.numpy().tofile(a.output/'expected.f32')
    specs = {}
    inputs = dict(hidden=hidden, valid=valid)
    for name, value in inputs.items():
        value.numpy().astype(np.float16).tofile(a.output/(name+'.f16'))
        specs[name] = dict(path=name+'.f16', shape=list(value.shape))
    module = compress(module, inputs, 'w8a16')
    begin = time.perf_counter()
    ep = torch.export.export(module, tuple(v.half() for v in inputs.values())).run_decompositions(get_decomp_table())
    converter = TorchConverter().add_exported_program(ep, entrypoint_name='main',
        input_names=list(inputs), output_names=['output'])
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(a.output/'model.aimodel')
    manifest = dict(asset=str((a.output/'model.aimodel').resolve()), inputs=specs,
        expected='expected.f32', active_positions=active, output_shape=list(expected.shape),
        flops=0, source_relative_rms=error, source_max_absolute=maximum,
        full_attention=True, relative_attention='sinusoidal', split_glu=a.split_glu, audio_seconds=len(pcm)/16000,
        export_seconds=time.perf_counter()-begin)
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved', a.output, flush=True)


if __name__ == '__main__':
    main()
