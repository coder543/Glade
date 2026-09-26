"""Fuse a short encoder prefix without changing windows or convolution context.

This is a diagnostic asset, not a complete distribution bundle. Compare it with
the same prefix of the validated whole-chunk encoder before exporting all layers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import load_source
from export_tiled import compress
from export_whole_encoder import WindowBatchedAttention
from export_utils import export
from tiled import EncoderTile


class EncoderPrefix(nn.Module):
    def __init__(self, source, count, window_batch):
        super().__init__()
        self.layers = nn.ModuleList([EncoderTile(source, i, halo=0) for i in range(count)])
        for i, layer in enumerate(self.layers):
            layer.layer.attn = WindowBatchedAttention(source.layers[i].attn, window_batch)

    def forward(self, hidden, mask, valid, importance):
        # Prefixes end at or before the first projector capture (layer 3), and
        # precede self-conditioning. The final output is the complete capture.
        for layer in self.layers:
            hidden = layer(hidden, mask, valid, importance)
        return hidden


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers', type=int, choices=[2, 4], default=2)
    args = p.parse_args()
    metadata = json.loads((args.base/'metadata.json').read_text())
    if (metadata.get('encoder_halo') != 0 or metadata['weight_precision'] != 'int8'
            or metadata.get('encoder_convolution_output_precision') != 'fp16'):
        p.error('requires the validated whole-chunk W8A16 encoder')
    fixture = json.loads((args.base/'manifest.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    inputs = {name: torch.from_numpy(np.fromfile(args.base/spec['path'], dtype=np.float16)
                                    .reshape(spec['shape']))
              for name, spec in fixture['inputs'].items()}
    source, _ = load_source(args.checkpoint, 'encoder')
    module = EncoderPrefix(source, args.layers, metadata['encoder_attention_window_batch']).float().eval()
    values = [v.float() for v in inputs.values()]
    expected = values[0]
    for i in range(args.layers):
        expected = EncoderTile(source, i, halo=0).float()(expected, *values[1:])
    actual = module(*values)
    relative = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
    assert relative < 1e-5, relative
    print('FP32 authoring relative RMS', relative, flush=True)
    expected.numpy().tofile(args.output/'expected.f32')
    specs = {}
    for name, tensor in inputs.items():
        tensor.numpy().tofile(args.output/f'{name}.f16')
        specs[name] = dict(path=f'{name}.f16', shape=list(tensor.shape))
    asset = args.output/'encoder_prefix.aimodel'
    manifest = dict(asset=str(asset.resolve()), base=str(args.base.resolve()), layers=args.layers,
                    inputs=specs, expected='expected.f32', output_shape=list(expected.shape),
                    active_positions=fixture['active_positions'], flops=0,
                    authoring_relative_rms=relative,
                    note='Unquantized FP32 oracle. Compare fused and split ANE execution separately; this is not a complete model.')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    export(compress(module, inputs, 'w8a16', preserve_conv=('down',)), inputs, asset)


if __name__ == '__main__':
    main()
