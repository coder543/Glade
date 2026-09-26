"""Compare GLU/depthwise schedules across four adjacent real encoder blocks."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from ane import compress
from conv_fusion import ConvFusionChain, unroll_compressed_depthwise
from export_block_chain_probe import Chain, metrics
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
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--variants', nargs='+',
        choices=['baseline', 'split-glu', 'unroll-depth', 'split-unroll'],
        default=['baseline', 'split-glu', 'unroll-depth'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, state = load(args.checkpoint)
    assert 0 <= args.start < args.start+args.blocks <= len(model.encoder.layers)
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
    hidden = Chain(list(model.encoder.layers[:args.start]), n, 1, 'n', fourier=False)(hidden, valid)
    inputs = dict(hidden=hidden, valid=valid)
    expected = Chain(sources, n, 1, 'n', fourier=False).eval()(**inputs)
    for variant in args.variants:
        split_glu = variant in ('split-glu', 'split-unroll')
        unroll_depth = variant in ('unroll-depth', 'split-unroll')
        root = args.output/f'{variant}-chain{args.start}-{args.start+args.blocks}-s{n}'
        root.mkdir(parents=True, exist_ok=True)
        module = ConvFusionChain(sources, n, split_glu, unroll_depth).eval()
        actual = module(**inputs)
        diagnostics = metrics(actual, expected)
        print(root, 'FP32', json.dumps(diagnostics), flush=True)
        assert diagnostics['relative_rms'] < 1e-5, diagnostics
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
        expected.numpy().tofile(root/'expected.f32')
        specifications = {}
        for name, value in inputs.items():
            value.numpy().astype(np.float16).tofile(root/f'{name}.f16')
            specifications[name] = dict(path=f'{name}.f16', shape=list(value.shape))
        if unroll_depth:
            # Quantize the original depthwise operator first; only then change
            # its execution graph. Do not independently quantize nine taps.
            module = ConvFusionChain(sources, n, split_glu, False).eval()
        module = compress(module, inputs, args.precision)
        half_inputs = tuple(value.half() for value in inputs.values())
        ep = torch.export.export(module, half_inputs)
        if unroll_depth:
            rewritten = unroll_compressed_depthwise(ep.module(), n, args.blocks)
            ep = torch.export.export(rewritten, half_inputs)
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
        manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
            expected='expected.f32', output_shape=list(expected.shape), active_positions=active,
            precision=args.precision, variant=variant,
            block_indices=list(range(args.start, args.start+args.blocks)),
            distinct_source_block_weights=True, includes_encoder_projector=False,
            authoring_diagnostics=diagnostics, flops=(2*ff+attention+conv)*args.blocks,
            relative_attention='fourier',
            conv_down_precision='fp16', batch_norm_constants_unchanged=True,
            depthwise_quantization=('Original nine-tap per-channel quantization preserved by post-compression rewrite.'
                if unroll_depth else 'Original convolution compression policy.'),
            split_glu_quantization='Splits output rows; original per-output-channel quantization groups are unchanged.',
            flops_scope='Original useful dense work; scheduling and accumulation order may change.',
            timing_purpose='One runtime invocation across adjacent independently weighted blocks.')
        (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(root, 'exported', flush=True)


if __name__ == '__main__':
    main()
