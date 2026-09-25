"""Small public-Core-AI experiment: dynamic shapes versus shared static functions.

Independent dense FP16 convolution chain, not a Granite export. All assets use
the same weights. Artifacts stay outside the source repository.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
import coreai_torch


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(543)
    model = nn.Sequential(*[nn.Conv2d(256, 256, 1, bias=False) for _ in range(4)]).eval().half()
    shapes = [288, 448, 576]
    cases = []
    for size in shapes:
        x = torch.randn(1, 256, 1, size).half() * .1
        expected = model.float()(x.float())
        model.half()
        x.numpy().tofile(args.output / f'input-{size}.f16')
        expected.numpy().tofile(args.output / f'expected-{size}.f32')
        cases.append(dict(size=size, input=f'input-{size}.f16', expected=f'expected-{size}.f32'))

    def add(converter, size, name, dynamic=False):
        x = torch.zeros(1, 256, 1, size, dtype=torch.float16)
        dynamic_shapes = ({'input': {3: torch.export.Dim('positions', min=32, max=1024)}} if dynamic else None)
        ep = torch.export.export(model, (x,), dynamic_shapes=dynamic_shapes)
        ep = ep.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name=name, input_names=['x'], output_names=['output'])

    for kind in ['dynamic', 'static-multi', 'static-single']:
        converter = coreai_torch.TorchConverter()
        if kind == 'static-multi':
            for size in shapes:
                add(converter, size, f'positions_{size}')
        else:
            add(converter, 288, 'main', dynamic=kind == 'dynamic')
        program = converter.to_coreai()
        program.optimize()
        asset = args.output / f'{kind}.aimodel'
        program.save_asset(asset)
        manifest = dict(asset=str(asset.resolve()), kind=kind, channels=256, depth=4,
                        cases=cases if kind != 'static-single' else cases[:1],
                        source_bytes=sum(f.stat().st_size for f in asset.rglob('*') if f.is_file()))
        (args.output / f'{kind}.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(kind, manifest['source_bytes'], flush=True)


if __name__ == '__main__':
    main()
