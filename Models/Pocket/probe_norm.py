"""Small public-API normalization controls for device-dependent Pocket errors."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from coreai_torch import TorchConverter,get_decomp_table

class NormControl(nn.Module):
    def __init__(self,layout):super().__init__();self.layout=layout
    def forward(self,x):
        if self.layout=='native':
            return torch.nn.functional.layer_norm(x.transpose(1,3),[1024],eps=1e-5).transpose(1,3)
        y=x.float() if self.layout=='fp32' else x
        y=y-y.mean(1,keepdim=True);y=y*torch.rsqrt(y.square().mean(1,keepdim=True)+1e-5)
        return y.to(x.dtype)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.manual_seed(4);torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=True)
    fixture=a.output/'fixture';fixture.mkdir(exist_ok=True);rows=[]
    x=torch.randn(1,1024,1,32).half()*3+2
    for layout in ['fp32','fp16','native']:
        model=NormControl(layout);inputs={'x':x};converter=TorchConverter()
        ep=torch.export.export(model,(x,)).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,input_names=['x'],output_names=['output'])
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/(layout+'.aimodel'))
        x.numpy().tofile(fixture/(layout+'-input.f16'))
        expected=model(x.float()).float().numpy();expected.tofile(fixture/(layout+'-expected.f32'))
        rows.append(dict(asset=layout,function='main',inputs=dict(x=dict(path=layout+'-input.f16',shape=list(x.shape))),
                         outputs=dict(output=dict(path=layout+'-expected.f32',shape=list(x.shape)))))
    (a.output/'reference.json').write_text(json.dumps(dict(stages=rows),indent=2)+'\n')
if __name__=='__main__':main()
