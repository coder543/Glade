"""Export persistent flat-W batching against independent original chunk blocks."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from ane import Block, compress
from flat_batch import FlatBlock
from reference import load, features


class Component(nn.Module):
    def __init__(self, block, part):
        super().__init__()
        self.block, self.part = block, part

    def forward(self, hidden, valid):
        if self.part == 'attention':
            return self.block.attention(hidden, valid)
        if self.part == 'ff1':
            return self.block.ff1(hidden)*valid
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
    parser.add_argument('--lanes', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--parts', nargs='+', choices=['ff1', 'conv', 'attention', 'block'], default=['block'])
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, state = load(args.checkpoint)
    pcm, sample_rate = sf.read(args.audio, dtype='float32')
    assert sample_rate == 16000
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
    source = model.encoder.layers[0]
    for lanes in args.lanes:
        assert lanes > 0
        # Distinct amplitudes expose accidental mixing across chunk boundaries.
        lane_inputs = [hidden*(1+0.1*lane) for lane in range(lanes)]
        # Also vary valid lengths to expose accidental cross-lane key masks.
        lane_masks = [valid.clone() for _ in range(lanes)]
        for lane, lane_mask in enumerate(lane_masks):
            if lane:
                lane_mask[..., max(1, active-3*lane):] = 0
        inputs = dict(hidden=torch.cat(lane_inputs, -1), valid=torch.cat(lane_masks, -1))
        for part in args.parts:
            root = args.output/f'{part}-s{n}-b{lanes}w'
            root.mkdir(parents=True, exist_ok=True)
            module = Component(FlatBlock(source, n, lanes), part).eval()
            oracle = Component(Block(source, n), part).eval()
            expected = torch.cat([oracle(value, mask) for value, mask in zip(lane_inputs, lane_masks)], -1)
            actual = module(**inputs)
            relative = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
            maximum_absolute = float((actual-expected).abs().max())
            assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
            assert relative < 1e-5, relative
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
            expected.numpy().tofile(root/'expected.f32')
            specifications = {}
            for name, value in inputs.items():
                value.numpy().astype(np.float16).tofile(root/f'{name}.f16')
                specifications[name] = dict(path=f'{name}.f16', shape=list(value.shape))
            module = compress(module, inputs, args.precision)
            ep = torch.export.export(module, tuple(value.half() for value in inputs.values()))
            ep = ep.run_decompositions(get_decomp_table())
            converter = TorchConverter()
            converter.add_exported_program(ep, entrypoint_name='main', input_names=list(inputs),
                output_names=['output'])
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(root/'model.aimodel')
            ff = 4*n*1024*4096
            attention = 8*n*1024**2+6*n*n*1024
            conv = 2*n*(3*1024**2+9*1024)
            flops = dict(ff1=ff, attention=attention, conv=conv, block=2*ff+attention+conv)[part]*lanes
            overhead = (2*n*n*1024+32*n**3)*lanes if part in ('attention', 'block') else 0
            manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
                expected='expected.f32', output_shape=list(expected.shape), active_positions=active,
                precision=args.precision, lanes=lanes, lane_capacity=n, persistent_flat_width=True,
                authoring_relative_rms=relative, authoring_max_absolute=maximum_absolute,
                flops=flops, authored_dense_flops=flops+overhead,
                relative_attention='fourier', flops_scope='Original useful dense operations '
                    'for independent chunks. Complete Fourier authoring MACs recorded separately.')
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(root, 'FP32 relative RMS', relative, flush=True)


if __name__ == '__main__':
    main()
