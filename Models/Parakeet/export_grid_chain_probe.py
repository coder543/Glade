"""Export exact single-chunk spatial grids through distinct real encoder blocks.

Default controls: 1x192, 3x64 and 6x32, each with four real blocks. This changes
logical scheduling shape without adding padding, batching independent chunks,
restricting attention, or separating the temporal convolution at row boundaries.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from ane import compress
from export_block_chain_probe import Chain, metrics
from grid_layout import GridChain
from reference import load, features


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--blocks', type=int, default=4)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--heights', type=int, nargs='+', default=[1, 3, 6])
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    args = parser.parse_args()
    assert args.frames > 0 and args.blocks > 0 and args.start >= 0
    assert all(height > 0 and args.frames % height == 0 for height in args.heights)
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
    prefix = Chain(list(model.encoder.layers[:args.start]), n, 1, 'n', fourier=False).eval()
    hidden = prefix(hidden, valid)
    oracle = Chain(sources, n, 1, 'n', fourier=False).eval()
    original_expected = oracle(hidden, valid)
    for height in args.heights:
        width = n//height
        inputs = dict(hidden=hidden.reshape(1, 1024, height, width),
            valid=valid.reshape(1, 1, height, width))
        expected = original_expected.reshape(1, 1024, height, width)
        root = args.output/f'chain{args.start}-{args.start+args.blocks}-s{n}-grid{height}x{width}'
        root.mkdir(parents=True, exist_ok=True)
        module = GridChain(sources, n, height).eval()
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
        flops = (2*ff+attention+conv)*args.blocks
        overhead = (2*n*n*1024+32*n**3)*args.blocks
        manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
            expected='expected.f32', output_shape=list(expected.shape),
            active_positions=active, precision=args.precision,
            sequence_capacity=n, grid_height=height, grid_width=width,
            independent_chunks=1, block_indices=list(range(args.start, args.start+args.blocks)),
            distinct_source_block_weights=True, includes_encoder_projector=False,
            authoring_diagnostics=diagnostics, flops=flops, authored_dense_flops=flops+overhead,
            relative_attention='fourier',
            flops_scope='Original useful dense operations at padded capacity across distinct '
                'blocks; all grid variants execute the same mathematics. Complete Fourier '
                'authoring MACs are separate; neither count is physical hardware occupancy.',
            layout_scope='The graph input, residuals, output and every pointwise projection/norm '
                'retain HxW. Only full attention mixing and the full temporal depthwise '
                'convolution flatten HxW into the original sequence. No row resets or boundaries.')
        (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(root, 'exported', flush=True)


if __name__ == '__main__':
    main()
