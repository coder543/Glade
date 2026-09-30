"""Check public Core AI dynamic matmul weights before considering host storage."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from coreai_torch import TorchConverter,get_decomp_table
from container import _five_value


class DynamicProjection(nn.Module):
    def forward(self,hidden,weight):
        return torch.matmul(weight,hidden.transpose(1,2)).transpose(1,2)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(543)
    with (a.checkpoint/'model.fermion').open('rb') as f:
        h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for r in h['index']:
            if r['n']=='encoder.layers.0.feed_forward1.linear1':
                weight=torch.from_numpy(_five_value(f.read(r['b']),r['shape']))[None,None]
                break
            f.seek(r['b'],1)
        else: raise ValueError('missing weight')
    hidden=torch.randn(1,1024,1,448).half()
    module=DynamicProjection().eval();expected=module(hidden.float(),weight.float())
    ep=torch.export.export(module,(hidden,weight)).run_decompositions(get_decomp_table())
    converter=TorchConverter();converter.add_exported_program(ep,input_names=['hidden','weight'],output_names=['output'])
    program=converter.to_coreai();program.optimize()
    a.output.mkdir(parents=True,exist_ok=False);program.save_asset(a.output/'model.aimodel')
    inputs=dict(hidden=hidden,weight=weight)
    for n,t in inputs.items():t.numpy().tofile(a.output/(n+'.f16'))
    expected.numpy().tofile(a.output/'expected.f32')
    (a.output/'manifest.json').write_text(json.dumps(dict(asset=str(a.output/'model.aimodel'),
        inputs={n:dict(path=n+'.f16',shape=list(t.shape)) for n,t in inputs.items()},
        expected='expected.f32',active_positions=448,output_shape=list(expected.shape),
        flops=2*1024*4096*448),indent=2)+'\n')


if __name__=='__main__':main()
