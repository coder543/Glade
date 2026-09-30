"""Test storing original relative weights before their constant transpose."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter,get_decomp_table
from container import _five_value
from compression import ExactRowPalette


class StoredTranspose(nn.Module):
    def __init__(self,weight,group):
        super().__init__()
        self.palette=ExactRowPalette(weight,group)

    def forward(self,hidden):
        return F.conv2d(hidden,self.palette(None).transpose(0,1))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--group',type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(543)
    with (a.checkpoint/'model.fermion').open('rb') as f:
        h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for r in h['index']:
            if r['n']=='encoder.layers.0.self_attn.relative_k_proj':
                weight=torch.from_numpy(_five_value(f.read(r['b']),r['shape']))[:128]
                break
            f.seek(r['b'],1)
        else: raise ValueError('missing relative weight')
    # Retain the sine/cosine permutation of the production sinusoidal form.
    weight=torch.cat([weight[:,0::2],weight[:,1::2]],1)[:,:,None,None]
    hidden=torch.randn(1,128,1,448).half()
    module=StoredTranspose(weight,a.group).eval()
    expected=F.conv2d(hidden.float(),weight.float().transpose(0,1))
    assert torch.equal(module.palette(None),weight)
    ep=torch.export.export(module,(hidden,)).run_decompositions(get_decomp_table())
    converter=TorchConverter(); converter.add_exported_program(ep,input_names=['hidden'],output_names=['output'])
    program=converter.to_coreai(); program.optimize()
    a.output.mkdir(parents=True,exist_ok=False); program.save_asset(a.output/'model.aimodel')
    hidden.numpy().tofile(a.output/'input.f16'); expected.numpy().tofile(a.output/'expected.f32')
    (a.output/'manifest.json').write_text(json.dumps(dict(asset=str(a.output/'model.aimodel'),
        inputs={'hidden':dict(path='input.f16',shape=list(hidden.shape))},expected='expected.f32',
        active_positions=448,output_shape=list(expected.shape),flops=2*128*1024*448),indent=2)+'\n')


if __name__=='__main__': main()
