"""Compare mathematically equivalent SiLU expressions on captured activations."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table


class Activations(nn.Module):
    def forward(self, x):
        return torch.cat([F.silu(x), x*x.sigmoid(), x/(1+torch.exp(-x)),
            0.5*x*(1+torch.tanh(0.5*x))], dim=2)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--convolution', type=Path, required=True)
    p.add_argument('--frames', type=int, default=576)
    p.add_argument('--active', type=int, default=250)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    source = np.fromfile(a.convolution, np.float32).reshape(1,1024,8,a.frames)
    x = torch.from_numpy(source[:,:,5:6].copy())
    x.numpy().astype(np.float16).tofile(a.output/'input.f16')
    expected = F.silu(x).repeat(1,1,4,1)
    module = Activations()
    torch.testing.assert_close(module(x), expected)
    expected.numpy().tofile(a.output/'expected.f32')
    ep = torch.export.export(module, (x.half(),)).run_decompositions(get_decomp_table())
    converter = TorchConverter().add_exported_program(ep, entrypoint_name='main',
        input_names=['x'], output_names=['output'])
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(a.output/'model.aimodel')
    manifest = dict(asset=str((a.output/'model.aimodel').resolve()),
        inputs=dict(x=dict(path='input.f16',shape=list(x.shape))),
        expected='expected.f32', output_shape=list(expected.shape), active_positions=a.active,
        flops=0, diagnostic_only=True,
        slices=['silu','x_sigmoid','x_div_one_plus_exp','tanh_identity'])
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Saved',a.output,flush=True)


if __name__ == '__main__':
    main()
