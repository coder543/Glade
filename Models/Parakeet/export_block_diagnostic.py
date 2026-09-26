"""Locate error within a block using the preceding native block's exact output."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from ane import Encoder, compress
from reference import load


class BlockDiagnostic(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, valid):
        states = [x]
        x = x+0.5*self.block.ff1(x)
        states.append(x)
        x = x+self.block.attention(x, valid)
        states.append(x)
        x = x+self.block.conv(x, valid)
        states.append(x)
        x = x+0.5*self.block.ff2(x)
        states.append(x)
        states.append(self.block.norm(x))
        return torch.cat(states, dim=2)


class ConvolutionDiagnostic(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, valid):
        conv = self.block.conv
        n = conv.norm(x)
        value, gate = conv.value(n), conv.gate(n).sigmoid()
        product = value*gate*valid
        depth = conv.depth(product)
        affine = depth*conv.scale+conv.bias
        activated = F.silu(affine)
        return torch.cat([n, value, gate, product, depth, affine, activated, conv.down(activated)], 2)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--native-layers', type=Path, required=True)
    p.add_argument('--native-block', type=Path,
        help='Diagnose convolution using this captured block diagnostic attention-residual output')
    p.add_argument('--frames', type=int, default=576)
    p.add_argument('--active', type=int, default=250)
    p.add_argument('--block', type=int, default=20)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert 0 < a.block < 24
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    model, _ = load(a.checkpoint)
    native = torch.from_numpy(np.fromfile(a.native_layers, np.float32).reshape(1,1024,25,a.frames))
    hidden = native[:, :, a.block-1:a.block].contiguous()
    if a.native_block:
        block_states = np.fromfile(a.native_block, np.float32).reshape(1,1024,6,a.frames)
        hidden = torch.from_numpy(block_states[:, :, 2:3].copy())
    valid = (torch.arange(a.frames) < a.active).float()[None, None, None]
    inputs = dict(hidden=hidden, valid=valid)
    encoder = Encoder(model, a.frames, start=a.block, stop=a.block+1,
        relative_attention='sinusoidal', split_glu=True).eval()
    wrapper = ConvolutionDiagnostic if a.native_block else BlockDiagnostic
    module = compress(wrapper(encoder.blocks[0]).eval(), inputs, 'w8a16')
    expected = module.float()(hidden, valid)
    assert torch.isfinite(expected).all()
    expected.numpy().tofile(a.output/'expected.f32')
    rms = None
    if not a.native_block:
        difference = expected[:, :, -1, :a.active]-native[:, :, a.block, :a.active]
        rms = float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(expected[:, :, -1, :a.active]))
        print('Production block output vs exact native input CPU oracle', rms, flush=True)
    specifications = {}
    for name, value in inputs.items():
        value.numpy().astype(np.float16).tofile(a.output/f'{name}.f16')
        specifications[name] = dict(path=f'{name}.f16', shape=list(value.shape))
    module.half()
    ep = torch.export.export(module, tuple(v.half() for v in inputs.values()))
    ep = ep.run_decompositions(get_decomp_table())
    converter = TorchConverter().add_exported_program(ep, entrypoint_name='main',
        input_names=list(inputs), output_names=['output'])
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(a.output/'model.aimodel')
    manifest = dict(asset=str((a.output/'model.aimodel').resolve()), inputs=specifications,
        expected='expected.f32', output_shape=list(expected.shape), active_positions=a.active,
        flops=0, diagnostic_only=True, precision='w8a16', block_index=a.block,
        production_output_vs_exact_input_cpu_relative_rms=rms,
        reference='Identical quantized weights, FP32 arithmetic, exact captured preceding native block',
        slices=(['conv_norm','value','sigmoid_gate','product_masked','depthwise','batch_norm','silu','down']
            if a.native_block else
            ['input','ff1_residual','attention_residual','convolution_residual','ff2_residual','output_norm']),
        caveat='Exposing intermediate states may change fusion. No performance claim.')
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved', a.output, flush=True)


if __name__ == '__main__':
    main()
