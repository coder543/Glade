"""Export isolated affine-folding/grouped-relative probes; no runtime defaults."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from ane import compress
from encoder_algebra import AlgebraBlock
from export_probe import Component
from reference import load, features


class Probe(nn.Module):
    def __init__(self, source, capacity, part, **options):
        super().__init__()
        self.block = AlgebraBlock(source, capacity, **options)
        self.part = part

    def forward(self, hidden, valid):
        if self.part == 'attention':
            return self.block.attention(hidden, valid)
        if self.part == 'ff1':
            # Undo the optional folded residual factor for the component test.
            return self.block.ff1(hidden)*valid*(self.block.ff_scale/0.5)
        if self.part == 'conv':
            return self.block.conv(hidden, valid)
        return self.block(hidden, valid)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--parts', nargs='+', choices=['attention', 'block', 'ff1', 'conv'],
        default=['attention', 'block'])
    parser.add_argument('--fold-constants', action='store_true')
    parser.add_argument('--fold-affine', action='store_true')
    parser.add_argument('--relative-group', type=int, choices=[0, 1, 2, 4, 8], default=0)
    parser.add_argument('--spatial-relative-output', action='store_true')
    parser.add_argument('--scale-query', action='store_true')
    parser.add_argument('--fold-relative-bias', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, state = load(args.checkpoint)
    pcm, sr = sf.read(args.audio, dtype='float32')
    assert sr == 16000
    n = args.frames
    mel, mask = features(pcm[:n*1280-160], state)
    active = (int(mask.sum())+7)//8
    x = mel.unsqueeze(1)
    for layer in model.encoder.subsampling.layers:
        x = layer(x)
    x = model.encoder.subsampling.linear(x.transpose(1, 2).flatten(2))
    hidden = torch.zeros(1, 1024, 1, n)
    hidden[..., :x.shape[1]] = x.transpose(1, 2).unsqueeze(2)
    valid = torch.zeros(1, 1, 1, n)
    valid[..., :active] = 1
    inputs = dict(hidden=hidden, valid=valid)
    options = dict(fold_constants=args.fold_constants, fold_affine=args.fold_affine,
        relative_group=args.relative_group, spatial_relative_output=args.spatial_relative_output,
        scale_query=args.scale_query, fold_relative_bias=args.fold_relative_bias)
    for part in args.parts:
        root = args.output/f'{part}-s{n}'
        root.mkdir(parents=True, exist_ok=True)
        module = Probe(model.encoder.layers[0], n, part, **options).eval()
        actual = module(**inputs)
        expected = Component(model, n, part, 0).eval()(**inputs)
        relative = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        maximum_absolute = float((actual-expected).abs().max())
        absolute_rms = float((actual-expected).square().mean().sqrt())
        # Affine reassociation changes FP32 accumulation order. Require a tight
        # aggregate error as well as a bounded elementwise comparison, and keep
        # both observed errors in the report rather than silently relaxing it.
        assert relative < 1e-5, relative
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
        expected.numpy().tofile(root/'expected.f32')
        specs = {}
        for name, value in inputs.items():
            value.numpy().astype(np.float16).tofile(root/f'{name}.f16')
            specs[name] = dict(path=f'{name}.f16', shape=list(value.shape))
        module = compress(module, inputs, args.precision)
        ep = torch.export.export(module, tuple(v.half() for v in inputs.values()))
        ep = ep.run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(ep, entrypoint_name='main', input_names=list(inputs),
            output_names=['output'])
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(root/'model.aimodel')
        d = 1024
        ff, attention, conv = 4*n*d*4096, 8*n*d*d+6*n*n*d, 2*n*(3*d*d+9*d)
        flops = dict(ff1=ff, attention=attention, conv=conv, block=2*ff+attention+conv)[part]
        manifest = dict(asset=str(root/'model.aimodel'), inputs=specs, expected='expected.f32',
            active_positions=active, output_shape=list(expected.shape), flops=flops,
            precision=args.precision,
            flops_scope='Original useful dense operations, excluding sinusoidal rewrite overhead.',
            authoring_relative_rms=relative, authoring_max_absolute=maximum_absolute,
            authoring_absolute_rms=absolute_rms, authoring_tolerance=dict(relative_rms=1e-5,
                elementwise_rtol=1e-4, elementwise_atol=2e-4), options=options)
        (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(root, 'FP32 relative RMS', relative, flush=True)


if __name__ == '__main__':
    main()
