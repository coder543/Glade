"""Compare exact normalization schedules inside the complete Fourier block.

Exports matched baseline, centered-variance affine, and moment-variance affine
graphs. The saved oracle is the original FP32 gather block, not a transformed
graph. No model inference or timing is run by merely importing this module.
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
from norm_fusion import AffineNorm, NormFusionBlock
from reference import load, features


class Probe(nn.Module):
    def __init__(self, block, part):
        super().__init__()
        self.block = block
        self.part = part

    def forward(self, hidden, valid):
        if self.part == 'ff1':
            return self.block.ff1(hidden)*valid
        if self.part == 'conv':
            return self.block.conv(hidden, valid)
        if self.part == 'norm':
            return self.block.norm(hidden)
        return self.block(hidden, valid)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--layer', type=int, choices=range(24), default=0)
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--parts', nargs='+', choices=['block', 'ff1', 'conv', 'norm'],
        default=['block'])
    parser.add_argument('--variants', nargs='+',
        choices=['baseline', 'affine', 'moments', 'moments-scaled16', 'channels-first'],
        default=['baseline', 'affine', 'moments'])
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
    # Later-layer probes use real intermediate activations, not layer-zero
    # features fed into weights from an unrelated depth.
    for source in model.encoder.layers[:args.layer]:
        hidden = Block(source, n).eval()(hidden, valid)
    inputs = dict(hidden=hidden, valid=valid)
    source = model.encoder.layers[args.layer]
    original = Block(source, n).eval()
    d = 1024
    ff = 4*n*d*4096
    attention = 8*n*d*d+6*n*n*d
    conv = 2*n*(3*d*d+9*d)
    flops = dict(ff1=ff, conv=conv, block=2*ff+attention+conv, norm=0)
    for variant in args.variants:
        for part in args.parts:
            root = args.output/f'{variant}-{part}-l{args.layer}-s{n}'
            root.mkdir(parents=True, exist_ok=True)
            module = Probe(NormFusionBlock(source, n, variant), part).eval()
            expected = Probe(original, part)(**inputs)
            normalization_ranges = {}
            hooks = []
            # Record actual normalization inputs inside the selected graph.
            # These FP32 diagnostics expose overflow/cancellation risk without
            # modifying its inputs, arithmetic, or exported outputs.
            def record_range(name, norm):
                def hook(_module, arguments):
                    value = arguments[0].double()
                    mean = value.mean(1, keepdim=True)
                    variance = (value-mean).square().mean(1, keepdim=True)
                    factor = norm.moment_scale
                    normalization_ranges[name] = dict(
                        minimum=float(value.min()), maximum=float(value.max()),
                        square_overflow_elements=int((value.abs() > 65504**0.5).sum()),
                        scaled_square_overflow_elements=int(
                            ((value/factor).abs() > 65504**0.5).sum()),
                        variance_minimum=float(variance.min()),
                        variance_maximum=float(variance.max()),
                        variance_overflow_positions=int((variance > 65504).sum()),
                        mean_over_std_maximum=float((mean.abs()/variance.sqrt()).max()),
                        epsilon=norm.epsilon, moment_scale=factor,
                        epsilon_rescaled=False)
                return hook
            for name, norm in module.named_modules():
                if isinstance(norm, AffineNorm):
                    hooks.append(norm.register_forward_pre_hook(record_range(name, norm)))
            actual = module(**inputs)
            for hook in hooks:
                hook.remove()
            delta = actual-expected
            relative = float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(expected))
            maximum_absolute = float(delta.abs().max())
            absolute_rms = float(delta.square().mean().sqrt())
            assert relative < 1e-5, relative
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
            expected.numpy().tofile(root/'expected.f32')
            specs = {}
            for name, value in inputs.items():
                value.numpy().astype(np.float16).tofile(root/f'{name}.f16')
                specs[name] = dict(path=f'{name}.f16', shape=list(value.shape))
            # A norm-only trace contains no convolutions or other configured
            # weight-quantization targets. Invoking the quantizer would fail
            # finalization because there are no fake-quantization nodes.
            effective_precision = 'fp16' if part == 'norm' else args.precision
            module = (module.half().eval() if part == 'norm'
                else compress(module, inputs, args.precision))
            ep = torch.export.export(module, tuple(v.half() for v in inputs.values()))
            ep = ep.run_decompositions(get_decomp_table())
            converter = TorchConverter()
            custom_norm_nodes = sum('sttcoreai_probe.channel_layer_norm' in str(node.target)
                for node in ep.graph.nodes)
            if variant == 'channels-first':
                # Failure to retain the custom op would silently benchmark the
                # decomposed graph instead of the intended native composite.
                expected_nodes = 5 if part == 'block' else 1
                assert custom_norm_nodes == expected_nodes, (custom_norm_nodes, expected_nodes)
                from channel_norm import register_lowering
                register_lowering(converter)
            else:
                assert custom_norm_nodes == 0
            converter.add_exported_program(ep, entrypoint_name='main', input_names=list(inputs),
                output_names=['output'])
            program = converter.to_coreai()
            program.optimize()
            program.save_asset(root/'model.aimodel')
            manifest = dict(asset=str(root/'model.aimodel'), inputs=specs, expected='expected.f32',
                active_positions=active, output_shape=list(expected.shape), flops=flops[part],
                precision=effective_precision, requested_precision=args.precision,
                compression_skipped_reason=('No weight-quantizable operations in norm-only graph.'
                    if part == 'norm' else None), variant=variant, layer=args.layer,
                relative_attention='full finite Fourier basis',
                flops_scope='Original useful dense operations; normalization-only reports zero dense MACs.',
                authoring_relative_rms=relative, authoring_max_absolute=maximum_absolute,
                authoring_absolute_rms=absolute_rms,
                authoring_tolerance=dict(relative_rms=1e-5, elementwise_rtol=1e-4,
                    elementwise_atol=2e-4),
                normalization_ranges=normalization_ranges,
                custom_norm_nodes=custom_norm_nodes,
                warning='Moment variance has greater cancellation risk; compiled quality must be checked.')
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(root, 'FP32 relative RMS', relative, flush=True)


if __name__ == '__main__':
    main()
