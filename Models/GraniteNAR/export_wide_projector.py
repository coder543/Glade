"""Batch projector linear work over positions while preserving windowed attention.

The original authoring applies large Conv2d projections to a batch of width-3
queries and width-15 keys. Flatten positions for pointwise work; reshape only
around the small per-window attention products. No windows attend to each other.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ane import Projector, CrossAttention, attention, bc1s
from common import load_source
from export_tiled import compress
from export_utils import export


def windows(x, width):
    b, d, _, s = x.shape
    return x.reshape(b, d, s // width, width).permute(0, 2, 1, 3).reshape(b * (s // width), d, 1, width)


def positions(x):
    n, d, _, width = x.shape
    return x.reshape(1, n, d, width).permute(0, 2, 1, 3).reshape(1, d, 1, n * width)


class WideCrossAttention(CrossAttention):
    def forward(self, query, encoded):
        qs = windows(self.q(query), 3).split(self.dim, dim=1)
        ks = windows(self.k(encoded), 15).split(self.dim, dim=1)
        vs = windows(self.v(encoded), 15).split(self.dim, dim=1)
        attended = torch.cat([attention(q, k, v, self.dim ** -0.5) for q, k, v in zip(qs, ks, vs)], dim=1)
        return self.out(positions(attended))


class WideProjector(Projector):
    def __init__(self, source):
        super().__init__(source)
        assert self.config.block_size == 15 and self.config.downsample_rate == 5
        for layer, original in zip(self.layers, source.qformer.layers):
            layer.attn = WideCrossAttention(original.cross_attention)

    def forward(self, multi, valid):
        c = self.config
        inputs = multi.split(c.encoder_dim, dim=1)
        hidden = F.gelu(self.project(torch.cat([norm(x) for norm, x in zip(self.norms, inputs)], dim=1))) * valid
        if hidden.shape[-1] % 15:
            hidden = F.pad(hidden, (0, 15 - hidden.shape[-1] % 15))
        hidden = windows(hidden, 15)
        n, d = hidden.shape[:2]
        query = hidden.reshape(n, d, 3, 5).mean(-1).unsqueeze(2) + self.query
        encoded = positions(hidden + self.positions)
        query = positions(query)
        for layer in self.layers:
            query = layer(query, encoded)
        return self.out(self.norm(query))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.base/'metadata.json').read_text())
    width = metadata['encoder_frames']
    if metadata['weight_precision'] != 'int8' or width % 15:
        p.error('requires a W8A16 bundle with full projector windows')
    for path in args.base.iterdir():
        if path.name not in ['metadata.json', 'projector.aimodel'] and (path.suffix == '.aimodel' or path.name in ['embeddings.f16', 'tokenizer.json', 'LICENSE', 'NOTICE']):
            (args.output/path.name).symlink_to(path.resolve())
    metadata['projector_linear_layout'] = 'all-positions'
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    source, _ = load_source(args.checkpoint, 'projector')
    features = bc1s(torch.from_numpy(np.load(args.reference/'encoder_multi.npy')))
    active = min(width, features.shape[-1])
    multi = F.pad(features[..., :active], (0, width - active)).half()
    valid = torch.zeros(1, 1, 1, width, dtype=torch.float16)
    valid[..., :active] = 1
    inputs = dict(multi=multi, valid=valid)
    expected = Projector(source).float()(multi.float(), valid.float())
    module = WideProjector(source).float()
    actual = module(multi.float(), valid.float())
    relative = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
    assert relative < 1e-5, relative
    specs = {}
    for name, tensor in inputs.items():
        tensor.numpy().tofile(args.output/f'{name}.f16')
        specs[name] = dict(path=f'{name}.f16', shape=list(tensor.shape))
    expected.numpy().astype(np.float32).tofile(args.output/'expected.f32')
    asset = args.output/'projector.aimodel'
    manifest = dict(asset=str(asset.resolve()), inputs=specs, expected='expected.f32', active_positions=active // 5,
                    output_shape=list(expected.shape), flops=0, authoring_relative_rms=relative)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('FP32 authoring relative RMS', relative, flush=True)
    export(compress(module, inputs, 'w8a16'), inputs, asset)


if __name__ == '__main__':
    main()
