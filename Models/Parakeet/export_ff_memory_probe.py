"""Export isolated hidden-channel FF tiling with an independent FP32 oracle."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from ane import Block, FeedForward, compress
from ff_memory import StreamedFeedForward, activation_estimate, replace_feed_forwards
from fourier_attention import FourierAttention
from reference import load, features


class Probe(nn.Module):
    def __init__(self, source, capacity, part, hidden_tile, spatial_tile):
        super().__init__()
        self.part = part
        self.block = Block(source, capacity)
        self.block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
        if hidden_tile:
            replace_feed_forwards(self.block, source, hidden_tile, spatial_tile)

    def forward(self, hidden, valid):
        if self.part == 'ff1':
            return self.block.ff1(hidden)*valid
        return self.block(hidden, valid)


def error_metrics(actual, expected):
    assert torch.isfinite(actual).all(), 'Nonfinite candidate output'
    assert torch.isfinite(expected).all(), 'Nonfinite oracle output'
    difference = (actual-expected).double()
    maximum = float(difference.abs().max())
    scale = float(expected.double().abs().max())
    index = np.unravel_index(int(difference.abs().argmax()), difference.shape)
    return dict(finite=True, relative_rms=float(torch.linalg.vector_norm(difference)/
            torch.linalg.vector_norm(expected.double())),
        absolute_rms=float(difference.square().mean().sqrt()), maximum_absolute=maximum,
        maximum_expected=scale, maximum_absolute_over_maximum_expected=maximum/scale,
        maximum_error_index=[int(x) for x in index],
        actual_at_maximum_error=float(actual[index]), expected_at_maximum_error=float(expected[index]))


def validate_fp64_feed_forwards(module, source, hidden, failure_position):
    """Check complete FFs against independent FP64 linear/LayerNorm expressions.

    Only a small position subset is needed because a FF does not mix positions.
    Include the largest-error position in addition to uniformly spaced samples.
    The source FP32 checkpoint is converted to FP64 without altering its values.
    This validates the reassociation itself independently of FP32 BLAS rounding.
    """
    positions = sorted(set(torch.linspace(0, hidden.shape[-1]-1, 8).long().tolist()
        + [failure_position]))
    samples = hidden[..., positions]
    x = samples.double().permute(0, 2, 3, 1)
    reports = {}
    for name, feed_name, norm_name in (
        ('ff1', 'feed_forward1', 'norm_feed_forward1'),
        ('ff2', 'feed_forward2', 'norm_feed_forward2')):
        feed, norm = getattr(source, feed_name), getattr(source, norm_name)
        normalized = F.layer_norm(x, (1024,), norm.weight.double(),
            norm.bias.double(), norm.eps)
        up = F.linear(normalized, feed.linear1.weight.double(),
            None if feed.linear1.bias is None else feed.linear1.bias.double())
        expected = F.linear(F.silu(up), feed.linear2.weight.double(),
            None if feed.linear2.bias is None else feed.linear2.bias.double()).permute(0, 3, 1, 2)
        candidate = copy.deepcopy(getattr(module.block, name)).double()
        actual = candidate(samples.double())
        metrics = error_metrics(actual, expected)
        metrics['positions'] = positions
        metrics['fp32_against_fp64'] = error_metrics(getattr(module.block, name)(samples), expected)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-9)
        assert metrics['relative_rms'] < 1e-12, metrics
        reports[name] = metrics
    return reports


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--hidden-tiles', type=int, nargs='+', default=[0, 256, 512, 1024, 2048])
    parser.add_argument('--spatial-tile', type=int, default=0)
    parser.add_argument('--parts', nargs='+', choices=['ff1', 'block'], default=['ff1', 'block'])
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--diagnostics-only', action='store_true',
        help='Run numerical checks and write diagnostics without converting any Core AI assets.')
    args = parser.parse_args()
    assert not args.spatial_tile or all(tile > 0 for tile in args.hidden_tiles)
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
    inputs = dict(hidden=hidden, valid=valid)
    source = model.encoder.layers[0]
    for hidden_tile in args.hidden_tiles:
        for part in args.parts:
            root = args.output/f'{part}-s{n}-h{hidden_tile}-t{args.spatial_tile}'
            root.mkdir(parents=True, exist_ok=True)
            module = Probe(source, n, part, hidden_tile, args.spatial_tile).eval()
            oracle = Probe(source, n, part, 0, 0).eval()
            expected, actual = oracle(**inputs), module(**inputs)
            metrics = error_metrics(actual, expected)
            relative, maximum_absolute = metrics['relative_rms'], metrics['maximum_absolute']
            proofs = validate_fp64_feed_forwards(module, source, hidden,
                metrics['maximum_error_index'][-1])
            diagnostics = dict(part=part, hidden_tile=hidden_tile, spatial_tile=args.spatial_tile,
                fp32=metrics, independent_fp64_feed_forward_proofs=proofs,
                original_elementwise_tolerance=dict(rtol=1e-4, atol=2e-4),
                acceptance=dict(finite=True, relative_rms_less_than=1e-5,
                    maximum_absolute_over_maximum_expected_less_than=1e-5,
                    independent_fp64_relative_rms_less_than=1e-12,
                    independent_fp64_elementwise=dict(rtol=1e-10, atol=1e-9)),
                acceptance_rationale='Hidden-channel tiling changes the summation order of a '
                    '4096-term FP32 projection. In the measured h512 FF1 diagnostic, the '
                    'output scale was 7212.34 and the global relative RMS error was 9.69e-7; '
                    'near-zero outputs produced by cancellation nevertheless failed the '
                    'original uniform 2e-4 absolute check. The tiled algebra agreed with an '
                    'independent FP64 FF expression to 1.88e-15 relative RMS. Both aggregate '
                    'and global-scale maximum error are therefore bounded explicitly, while '
                    'the original elementwise result is retained. These authoring checks '
                    'do not replace compiled full-model transcription quality validation.')
            try:
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
                diagnostics['original_elementwise_check_passed'] = True
            except AssertionError as error:
                diagnostics['original_elementwise_check_passed'] = False
                diagnostics['original_elementwise_failure'] = str(error)
            (root/'numerical-diagnostics.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
            print(root, json.dumps(diagnostics), flush=True)
            assert relative < 1e-5, relative
            assert metrics['maximum_absolute_over_maximum_expected'] < 1e-5, metrics
            if args.diagnostics_only:
                continue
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
            manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
                expected='expected.f32', output_shape=list(expected.shape), active_positions=active,
                precision=args.precision, hidden_tile=hidden_tile, spatial_tile=args.spatial_tile,
                authoring_relative_rms=relative, authoring_max_absolute=maximum_absolute,
                authoring_diagnostics=diagnostics,
                flops=ff if part == 'ff1' else 2*ff+attention+conv,
                flops_scope='Original useful dense operations; hidden tiling preserves all MACs.',
                relative_attention='fourier',
                quantization_note='Independently quantized down slices use per-output scales within each slice; '
                    'these differ from scales across all 4096 hidden channels. FP16 mode isolates tiling.',
                activation_estimate=activation_estimate(n, hidden_tile or 4096, args.spatial_tile))
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(root, 'FP32 relative RMS', relative, flush=True)


if __name__ == '__main__':
    main()
