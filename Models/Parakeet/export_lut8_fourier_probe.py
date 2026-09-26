"""Compare LUT8 and linear W8 on the exact Fourier encoder block or FF1.

Default: --compression lut8 --parts ff1 block. Use a separate output directory
with --compression w8 for the matching linear-quantization control. This is an
authoring experiment only; native calibration and transcript checks are required.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

# Set these before importing NumPy/PyTorch. Clustering remains single-process;
# the underlying math libraries must not oversubscribe other benchmark work.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'

import torch
from torch import nn
import export_algebra_probe as harness
from ane import Block, FeedForward
from fourier_attention import FourierAttention


compression_mode = 'lut8'
rounding_precision = 6
compression_reports = {}


class PaletteProbe(nn.Module):
    def __init__(self, source, capacity, part, **options):
        super().__init__()
        assert not any(options.values()), 'Keep compression separate from algebra variants'
        assert part in ('ff1', 'block'), 'This probe supports --parts ff1 block'
        self.part = part
        if part == 'ff1':
            # Retain the ordinary naming but avoid clustering unused block
            # components when measuring the feed-forward layer alone.
            self.block = nn.Module()
            self.block.ff1 = FeedForward(source.feed_forward1, source.norm_feed_forward1)
        else:
            self.block = Block(source, capacity)
            self.block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)

    def forward(self, hidden, valid):
        if self.part == 'ff1':
            return self.block.ff1(hidden)*valid
        return self.block(hidden, valid)


def compression_configuration(module, config, module_config):
    config.set_module_type(nn.Conv2d, module_config)
    included, excluded = [], []
    for name, child in module.named_modules():
        if not isinstance(child, nn.Conv2d):
            continue
        value = dict(name=name, shape=list(child.weight.shape), weights=child.weight.numel())
        if '.relative' in name or name.endswith('.conv.down'):
            config.set_module_name(name, None)
            excluded.append(value)
        else:
            included.append(value)
    return included, excluded


def compress(module, inputs, precision):
    assert precision == 'w8a16', 'Use the normal Fourier probe for an FP16 control'
    part = module.part
    expected = module(**inputs).float().detach()
    float32_inputs = tuple(value.float() for value in inputs.values())
    if compression_mode == 'lut8':
        from coreai_opt.palettization import (KMeansPalettizer,
            KMeansPalettizerConfig, ModuleKMeansPalettizerConfig)
        from coreai_opt.palettization.spec import PalettizationSpec, PerTensorGranularity
        config = KMeansPalettizerConfig(global_config=None)
        module_config = ModuleKMeansPalettizerConfig(
            op_state_spec={'weight': PalettizationSpec(n_bits=8,
                granularity=PerTensorGranularity(), cluster_dim=1,
                enable_per_channel_scale=False)},
            enable_fast_kmeans_mode=True, rounding_precision=rounding_precision)
        included, excluded = compression_configuration(module, config, module_config)
        compressor = KMeansPalettizer(module, config)
    else:
        from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
        config = QuantizerConfig(global_config=None)
        included, excluded = compression_configuration(module, config,
            ModuleQuantizerConfig.presets.w8(axis=0))
        compressor = Quantizer(module, config)
    report = dict(mode=compression_mode, selected_convolutions=included,
        fp16_convolutions=excluded, selected_weight_count=sum(v['weights'] for v in included),
        fp16_weight_count=sum(v['weights'] for v in excluded),
        torch_intraop_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(), clustering_workers=1)
    if compression_mode == 'lut8':
        report['palette'] = dict(index_bits=8, granularity='per tensor', cluster_dimension=1,
            entries_per_tensor=256, lut_dtype='fp16', enable_per_channel_scale=False,
            fast_kmeans=True, decimal_rounding_precision=rounding_precision,
            rounding_caveat='Clustering uses weights cast to FP16 and rounded to this many decimal places.')
    print(f'{part}: preparing {compression_mode}, {len(included)} matrices, '
          f'{report["selected_weight_count"]:,} weights, one clustering worker', flush=True)
    begin = time.perf_counter()
    prepared = (compressor.prepare(tuple(inputs.values()), num_workers=1)
        if compression_mode == 'lut8' else compressor.prepare(tuple(inputs.values())))
    report['prepare_seconds'] = time.perf_counter()-begin
    # Keep this diagnostic in FP32: the first block can contain activations
    # whose squared centered values overflow a literal FP16 LayerNorm. Core AI
    # may recognize and lower that pattern safely, so eager FP16 error would
    # conflate quantization with a different normalization execution path.
    # Compression wrappers may implement dtype/mode mutation without returning
    # self, unlike ordinary nn.Module; retain the object returned by prepare.
    prepared.float()
    prepared.eval()
    compressed_output = prepared(*float32_inputs).float()
    assert torch.isfinite(compressed_output).all()
    difference = compressed_output-expected
    report['prepared_fp32_relative_rms'] = float(
        torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(expected))
    report['prepared_fp32_absolute_rms'] = float(difference.square().mean().sqrt())
    report['prepared_fp32_max_absolute'] = float(difference.abs().max())
    report['prepared_diagnostic_scope'] = ('Compressed weights evaluated with FP32 operations and inputs; '
        'excludes native FP16 execution and final FP16 palette rounding.')
    begin = time.perf_counter()
    finalized = compressor.finalize()
    finalized.half()
    finalized.eval()
    report['finalize_seconds'] = time.perf_counter()-begin
    report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['peak_rss_scope'] = 'macOS process high-water mark, including source checkpoint and earlier parts'
    compression_reports[part] = report
    print(f'{part}: prepare {report["prepare_seconds"]:.3f}s, '
          f'finalize {report["finalize_seconds"]:.3f}s, '
          f'prepared FP32 relative RMS {report["prepared_fp32_relative_rms"]:.6g}', flush=True)
    return finalized


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--compression', choices=['lut8', 'w8'], default='lut8')
    parser.add_argument('--rounding-precision', type=int, choices=[4, 5, 6], default=6)
    args, remaining = parser.parse_known_args()
    compression_mode, rounding_precision = args.compression, args.rounding_precision
    sys.argv = [sys.argv[0]]+remaining
    if '--parts' not in sys.argv:
        sys.argv += ['--parts', 'ff1', 'block']
    torch.set_num_interop_threads(1)
    harness.Probe = PaletteProbe
    harness.compress = compress
    # The palettizer tracks tensor version counters while tracing module
    # boundaries. Inference-mode tensors deliberately lack those counters.
    # Retain no-grad authoring without the harness's inference-mode decorator.
    with torch.no_grad():
        harness.main.__wrapped__()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        part = path.parent.name.split('-s', 1)[0]
        if part not in compression_reports:
            continue
        capacity = value['inputs']['hidden']['shape'][-1]
        value['relative_basis'] = dict(kind='full finite real DFT',
            period=2*capacity-1, channels=2*capacity, truncated_frequencies=0)
        value['precision'] = 'lut8a16' if compression_mode == 'lut8' else 'w8a16'
        value['compression_report'] = compression_reports[part]
        value['quality_caveat'] = 'Prepared PyTorch error is diagnostic; verify native outputs and full transcripts separately.'
        path.write_text(json.dumps(value, indent=2)+'\n')
