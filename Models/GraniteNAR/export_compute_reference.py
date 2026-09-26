"""Validated dense FP16 convolution-chain calibration; Core AI public APIs.

This is an independent harness, not a port of the private-API ANE benchmark.
Orthogonal, dense weights keep deep chains finite without activation clipping.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from export_utils import export


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--spatial', type=int, default=64)
    p.add_argument('--depth', type=int, default=128)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(543)
    args.output.mkdir(parents=True, exist_ok=False)
    channels = 512
    h = torch.ones(1, 1)
    while h.shape[0] < channels:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / channels**0.5
    layers = []
    for _ in range(args.depth):
        layer = nn.Conv2d(channels, channels, 1, bias=False)
        signs = torch.randint(0, 2, (channels,)).float() * 2 - 1
        layer.weight.copy_((h[torch.randperm(channels)][:, torch.randperm(channels)] * signs).reshape(channels, channels, 1, 1))
        layers.append(layer)
    model = nn.Sequential(*layers).eval().half()
    x = torch.randn(1, channels, args.spatial, args.spatial).half() * 0.1
    # FP32 accumulation oracle using exactly the FP16-rounded source weights.
    expected = model.float()(x.float())
    model.half()
    export(model, dict(x=x), args.output/'chain.aimodel')
    x.numpy().tofile(args.output/'input.f16')
    expected.numpy().tofile(args.output/'expected.f32')
    manifest = dict(asset=str((args.output/'chain.aimodel').resolve()), inputs=dict(x=dict(path='input.f16', shape=list(x.shape))),
                    expected='expected.f32', active_positions=args.spatial, output_shape=list(x.shape),
                    flops=2*channels**2*args.spatial**2*args.depth, depth=args.depth, spatial=args.spatial,
                    note='Dense FP16 1x1 convolutions; two operations per MAC; independent FP32 oracle with FP16-rounded weights.')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
