"""Separate weight quantization from FP16 rounding in a native fixture check.

The FP16 reference rounds operator outputs to half precision but accumulates
convolutions and matrix products in FP32. This is a numerical diagnostic, not
an emulation of the ANE's undocumented internal accumulation order.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from ane import Encoder, compress
from long_context import TiledSubsampling
from reference import load, identity


def relative_rms(actual, expected):
    assert torch.isfinite(actual).all() and actual.shape == expected.shape
    return float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))


class FP32Accumulate(TorchDispatchMode):
    # Quantized modules can call ATen directly, bypassing functional.conv2d.
    products = {torch.ops.aten.conv2d.default, torch.ops.aten.matmul.default,
                torch.ops.aten.convolution.default, torch.ops.aten._convolution.default,
                torch.ops.aten.mm.default, torch.ops.aten.bmm.default,
                torch.ops.aten.mv.default, torch.ops.aten.addmm.default}

    def __init__(self):
        super().__init__()
        self.promoted_products = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in self.products and any(isinstance(v, torch.Tensor) and v.dtype == torch.float16 for v in args):
            self.promoted_products += 1
            promoted = tuple(v.float() if isinstance(v, torch.Tensor) and v.dtype == torch.float16 else v for v in args)
            return func(*promoted, **(kwargs or {})).half()
        return func(*args, **(kwargs or {}))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--in-memory-checkpoint', action='store_true',
        help='Read weights into RAM instead of memory-mapping a network checkpoint')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--diagnostics', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--precisions', nargs='+', choices=['fp32', 'fp16_storage_fp32_mac'], default=['fp32'])
    p.add_argument('--native-subsampling', type=Path,
        help='Feed the captured native subsampling tensor to isolate the encoder')
    a = p.parse_args()
    torch.set_num_threads(2)
    metadata = json.loads((a.source/'metadata.json').read_text())
    reference = json.loads((a.source/'reference.json').read_text())
    model, _ = load(a.checkpoint, memory_map=not a.in_memory_checkpoint)
    assert identity(model) == (metadata['repository'], metadata['revision'])
    capacity = metadata['frame_buckets'][0]
    mel = torch.from_numpy(np.fromfile(a.source/'reference-features.f32', np.float32).reshape(1, -1, 128))
    x = torch.zeros(1, 1, 128, capacity*8)
    x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
    masks = [(torch.arange(capacity*8//d) < (mel.shape[1]+d-1)//d).float()[None, None, :, None]
             for d in (2, 4, 8)]
    inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2])
    subsampling = TiledSubsampling(model, metadata.get('subsampling_tile_frames', 192),
        metadata.get('subsampling_projection_scale', 1),
        metadata.get('subsampling_output_scale', 1)).eval()
    output_scale = metadata.get('subsampling_output_scale', 1)
    original_hidden = subsampling(**inputs)*output_scale
    original_hidden.numpy().tofile(a.source/'reference-subsampling.f32')
    subsampling = compress(subsampling, inputs, metadata['precision'])
    valid = torch.zeros(1, 1, 1, capacity)
    valid[..., :reference['encoder_frames']] = 1
    hidden = subsampling.float()(**{k: v.half().float() for k, v in inputs.items()})*output_scale
    encoder = Encoder(model, capacity, relative_attention=metadata['relative_attention'],
        split_glu=metadata.get('split_glu', False)).eval()
    if metadata.get('native_layer_norm', False):
        from layout_attention import replace_norms
        replace_norms(encoder)
    if metadata.get('bounded_norm_variance', False):
        from layout_attention import bound_norm_variance
        bound_norm_variance(encoder)
    if metadata.get('accurate_silu', False):
        from activation import replace_silu
        assert replace_silu(encoder) == 72
    encoder = compress(encoder, dict(hidden=hidden, valid=valid), metadata['precision'])
    expected = torch.from_numpy(np.fromfile(a.source/'reference-encoder.f32', np.float32).reshape(-1, 640))
    native = torch.from_numpy(np.fromfile(a.diagnostics/'encoder.f32', np.float32).reshape(640, -1).T.copy()[:len(expected)])
    report = dict(repository=metadata['repository'], revision=metadata['revision'], capacity=capacity,
        native_layer_norm=metadata.get('native_layer_norm', False),
        native_subsampling=str(a.native_subsampling) if a.native_subsampling else None,
        native_to_fp32_source_relative_rms=relative_rms(native, expected),
        note=__doc__.strip(), references={})
    with FP32Accumulate() as accumulation:
        for precision, dtype in [('fp32', torch.float32), ('fp16_storage_fp32_mac', torch.float16)]:
            if precision not in a.precisions:
                continue
            subsampling.to(dtype); encoder.to(dtype)
            hidden = subsampling(**{k: v.half().to(dtype) for k, v in inputs.items()})*output_scale
            hidden.float().numpy().tofile(a.source/f'reference-subsampling-quantized-{precision}.f32')
            if a.native_subsampling:
                hidden = torch.from_numpy(np.fromfile(a.native_subsampling, np.float32).reshape(hidden.shape)).to(dtype)
            encoded = encoder(hidden, valid.to(dtype))[0, :, 0, :len(expected)].T.float()
            encoded.numpy().tofile(a.source/f'reference-quantized-{precision}.f32')
            report['references'][precision] = dict(to_fp32_source_relative_rms=relative_rms(encoded, expected),
                native_to_quantized_relative_rms=relative_rms(native, encoded))
            print(precision, report['references'][precision], flush=True)
    if 'fp16_storage_fp32_mac' in a.precisions:
        assert accumulation.promoted_products > 0
    report['fp16_products_accumulated_in_fp32'] = accumulation.promoted_products
    a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
