"""Compare lane layouts across multiple adjacent, distinct encoder blocks.

Unlike a one-block microbenchmark, each invocation amortizes public runtime
dispatch over a real chain of independently weighted layers. Attention/context
and temporal-convolution chunk boundaries remain unchanged.
"""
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
from fourier_attention import FourierAttention
from reference import load, features


class Chain(nn.Module):
    def __init__(self, sources, capacity, lanes, layout, fourier=True):
        super().__init__()
        self.blocks = nn.ModuleList()
        for source in sources:
            if layout == 'w':
                assert fourier
                block = FlatBlock(source, capacity, lanes)
            else:
                block = Block(source, capacity)
                if fourier:
                    block.attention = FourierAttention(source.self_attn,
                        source.norm_self_att, capacity)
            self.blocks.append(block)

    def forward(self, hidden, valid):
        for block in self.blocks:
            hidden = block(hidden, valid)
        # Deliberately omit encoder_projector, including for chains ending at24.
        return hidden


def metrics(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    difference = (actual-expected).double()
    return dict(relative_rms=float(torch.linalg.vector_norm(difference)/
            torch.linalg.vector_norm(expected.double())),
        maximum_absolute=float(difference.abs().max()),
        maximum_expected=float(expected.abs().max()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--blocks', type=int, default=4)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--batch', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--layouts', nargs='+', choices=['n', 'h', 'w'], default=['n', 'h', 'w'])
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    args = parser.parse_args()
    assert args.frames > 0 and args.blocks > 0 and args.start >= 0
    torch.set_num_threads(2)
    model, state = load(args.checkpoint)
    assert args.start+args.blocks <= len(model.encoder.layers)
    sources = list(model.encoder.layers[args.start:args.start+args.blocks])
    assert len({source.feed_forward1.linear1.weight.data_ptr() for source in sources}) == args.blocks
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
    oracle = Chain(sources, n, 1, 'n', fourier=False).eval()
    prefix = Chain(list(model.encoder.layers[:args.start]), n, 1, 'n', fourier=False).eval()
    for lanes in args.batch:
        assert lanes > 0
        lane_inputs, lane_masks, lane_outputs = [], [], []
        for lane in range(lanes):
            value, lane_mask = hidden*(1+0.1*lane), valid.clone()
            if lane:
                lane_mask[..., max(1, active-3*lane):] = 0
            value = prefix(value, lane_mask)
            lane_inputs.append(value)
            lane_masks.append(lane_mask)
            lane_outputs.append(oracle(value, lane_mask))
        for layout in args.layouts:
            axis = dict(n=0, h=2, w=3)[layout]
            inputs = dict(hidden=torch.cat(lane_inputs, axis), valid=torch.cat(lane_masks, axis))
            expected = torch.cat(lane_outputs, axis)
            root = args.output/f'chain{args.start}-{args.start+args.blocks}-s{n}-b{lanes}{layout}'
            root.mkdir(parents=True, exist_ok=True)
            module = Chain(sources, n, lanes, layout).eval()
            actual = module(**inputs)
            diagnostics = metrics(actual, expected)
            (root/'numerical-diagnostics.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
            print(root, 'FP32', json.dumps(diagnostics), flush=True)
            assert diagnostics['relative_rms'] < 1e-5, diagnostics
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
            flops = (2*ff+attention+conv)*lanes*args.blocks
            overhead = (2*n*n*1024+32*n**3)*lanes*args.blocks
            manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
                expected='expected.f32', output_shape=list(expected.shape),
                active_positions=active, active_positions_by_lane=[int(m.sum()) for m in lane_masks],
                precision=args.precision, lanes=lanes, lane_capacity=n, lane_layout=layout,
                block_indices=list(range(args.start, args.start+args.blocks)),
                distinct_source_block_weights=True, includes_encoder_projector=False,
                authoring_diagnostics=diagnostics,
                flops=flops, authored_dense_flops=flops+overhead,
                relative_attention='fourier',
                flops_scope='Original useful dense operations at padded capacity, across real distinct '
                    'blocks and independent chunks. Complete Fourier authoring MACs are separate; '
                    'neither estimates compiler-executed operations or hardware occupancy.',
                timing_purpose='Amortize one public runtime dispatch over multiple real adjacent '
                    'blocks. Compare per-lane time; do not interpret one-block batching gains '
                    'as weight reuse without this longer-chain or full-model control.')
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(root, 'exported', flush=True)


if __name__ == '__main__':
    main()
