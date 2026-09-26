"""Probe fixed encoder functions sharing one source-weight payload.

Separate public TorchConverter entry points accommodate the fixed window-group
loop. All functions use the same first-layer weights and the same valid speech;
only padding changes. This does not produce a complete model bundle.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table

from common import load_source
from export_tiled import compress
from export_whole_encoder import WindowBatchedAttention
from tiled import EncoderTile


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[1200, 2400, 2800, 3200])
    p.add_argument('--active-frames', type=int, default=1000)
    args = p.parse_args()
    if args.frames != sorted(set(args.frames)) or any(s <= 0 or s > 3200 or s % 200 for s in args.frames):
        p.error('frames must be increasing multiples of 200 within 200...3200')
    if not 0 < args.active_frames <= args.frames[0]:
        p.error('active frames must fit the smallest shape')
    metadata = json.loads((args.base/'metadata.json').read_text())
    if (metadata.get('encoder_halo') != 0 or metadata['weight_precision'] != 'int8'
            or metadata.get('encoder_convolution_output_precision') != 'fp16'):
        p.error('requires the validated whole-chunk W8A16 encoder')
    fixture = json.loads((args.base/'manifest.json').read_text())
    spec = fixture['inputs']['hidden']
    speech = torch.from_numpy(np.fromfile(args.base/spec['path'], dtype=np.float16).reshape(spec['shape']))
    if args.active_frames > speech.shape[-1]:
        p.error('fixture is too short')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    source, _ = load_source(args.checkpoint, 'encoder')
    converter = TorchConverter()
    cases = []
    first = None
    for size in args.frames:
        hidden = torch.zeros(1, 160, 1, size, dtype=torch.float16)
        hidden[..., :args.active_frames] = speech[..., :args.active_frames]
        valid = torch.zeros(1, 1, 1, size, dtype=torch.float16)
        valid[..., :args.active_frames] = 1
        mask = ((1-valid.reshape(size//200, 200, 1, 1))*-40000).expand(-1, -1, 1, 200).contiguous()
        inputs = dict(hidden=hidden, mask=mask, valid=valid, importance=torch.zeros_like(valid))
        module = EncoderTile(source, 0, halo=0)
        module.layer.attn = WindowBatchedAttention(source.layers[0].attn, metadata['encoder_attention_window_batch'])
        expected = EncoderTile(source, 0, halo=0).float()(*[v.float() for v in inputs.values()])
        actual = module.float()(*[v.float() for v in inputs.values()])
        relative = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
        assert relative < 1e-5, relative
        active = expected[..., :args.active_frames]
        if first is None:
            first = active.clone()
        padding_error = float(torch.linalg.vector_norm(active - first) / torch.linalg.vector_norm(first))
        assert padding_error < 1e-5, padding_error
        expected.numpy().tofile(args.output/f'expected-{size}.f32')
        specs = {}
        for name, tensor in inputs.items():
            filename = f'{name}-{size}.f16'
            tensor.numpy().tofile(args.output/filename)
            specs[name] = dict(path=filename, shape=list(tensor.shape))
        name = f'frames_{size}'
        cases.append(dict(size=size, function=name, inputs=specs, expected=f'expected-{size}.f32',
                          active_positions=args.active_frames, authoring_relative_rms=relative,
                          padding_relative_rms=padding_error))
        module = compress(module, inputs, 'w8a16', preserve_conv=('down',))
        ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name=name, input_names=list(inputs), output_names=['output'])
        print('Authored', name, 'relative RMS', relative, 'padding RMS', padding_error, flush=True)
        del module, ep, inputs, expected, actual
        gc.collect()
    program = converter.to_coreai()
    program.optimize()
    asset = args.output/'encoder_shapes.aimodel'
    program.save_asset(asset)
    source_bytes = sum(f.stat().st_size for f in asset.rglob('*') if f.is_file())
    baseline = args.base/'encoder_0.aimodel'
    baseline_bytes = sum(f.stat().st_size for f in baseline.rglob('*') if f.is_file())
    manifest = dict(asset=str(asset.resolve()), kind='encoder-shared-static', channels=1024, depth=1,
                    cases=cases, source_bytes=source_bytes, fixed_source_bytes=baseline_bytes)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved bytes', source_bytes, 'fixed bytes', baseline_bytes, flush=True)


if __name__ == '__main__':
    main()
