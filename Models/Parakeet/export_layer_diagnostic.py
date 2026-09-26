"""Expose encoder block outputs to locate native numerical divergence.

This is a diagnostic graph, not a distributable model or performance benchmark:
returning intermediate activations can change compiler fusion decisions.
"""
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


class LayerDiagnostic(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, hidden, valid):
        states = []
        for block in self.encoder.blocks:
            hidden = block(hidden, valid)
            states.append(hidden)
        states.append(F.pad(self.encoder.project(hidden), (0, 0, 0, 0, 0, 384)))
        return torch.cat(states, dim=2)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--subsampling', type=Path, required=True)
    p.add_argument('--frames', type=int, default=576)
    p.add_argument('--active', type=int, default=250)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    model, _ = load(a.checkpoint)
    hidden = torch.from_numpy(np.fromfile(a.subsampling, np.float32).reshape(1, 1024, 1, a.frames))
    valid = (torch.arange(a.frames) < a.active).float()[None, None, None]
    inputs = dict(hidden=hidden, valid=valid)
    encoder = Encoder(model, a.frames, relative_attention='sinusoidal', split_glu=True).eval()
    module = compress(LayerDiagnostic(encoder).eval(), inputs, 'w8a16')
    expected = module.float()(hidden, valid)
    assert torch.isfinite(expected).all()
    expected.numpy().tofile(a.output/'expected.f32')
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
        flops=0, diagnostic_only=True, precision='w8a16',
        reference='Identical quantized weights, FP32 arithmetic, exact captured native subsampling',
        slices=[f'block_{i}' for i in range(24)]+['encoder_projection_padded'],
        caveat=__doc__.strip())
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved', a.output, flush=True)


if __name__ == '__main__':
    main()
