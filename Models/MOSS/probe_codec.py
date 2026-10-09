"""Bounded MOSS codec group authoring from original FP32 source fixtures."""
import argparse
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from coreai_torch import TorchConverter,get_decomp_table
from codec_graphs import Group


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',type=int,choices=[0,2,4,6],default=0)
    p.add_argument('--group',type=int,default=0)
    p.add_argument('--positions',type=int,default=64)
    p.add_argument('--unfold-scales',action='store_true')
    p.add_argument('--robust-normalization',action='store_true')
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    prefix=f'decoder.{a.stage}.transformer.layers.'
    state={}
    for key,file in index.items():
        if key.startswith(prefix) and int(key[len(prefix):].split('.')[0]) in range(a.group*4,a.group*4+4):
            with safe_open(str(a.checkpoint/file),framework='pt') as f:state[key]=f.get_tensor(key)
    heads=20 if a.stage==0 else 12;channels=heads*64
    module=Group(state,a.stage,a.group*4,4,heads,not a.unfold_scales,a.robust_normalization).eval()
    source=load_file(str(a.fixture/f'stage-{a.stage}-group-{a.group}-input.safetensors'))['hidden']
    target=load_file(str(a.fixture/f'stage-{a.stage}-group-{a.group}-output.safetensors'))['hidden']
    count=source.shape[1];assert count<=a.positions
    context=[128,256,512,1024][a.stage//2]
    angle=torch.arange(a.positions)[:,None]*torch.exp(torch.arange(32)*(-torch.log(torch.tensor(10000.))*2/64))[None]
    cos=angle.cos().repeat(1,2).T[None,:,None];sin=angle.sin().repeat(1,2).T[None,:,None]
    causal=(torch.arange(a.positions)[:,None]<=torch.arange(a.positions)[None]) & (torch.arange(a.positions)[:,None]<count)
    mask=torch.cat([torch.full((context,a.positions),-40000.),torch.where(causal,0.,-40000.)],0)[None,:,None]
    inputs=dict(hidden=F.pad(source.transpose(1,2).unsqueeze(2),(0,a.positions-count)),cos=cos,sin=sin,mask=mask,
                keys=torch.zeros(1,channels*4,1,context),values=torch.zeros(1,channels*4,1,context))
    actual=module(**inputs)[0][...,:count].transpose(1,3)[:,:,0]
    error=float(torch.linalg.vector_norm(actual-target)/torch.linalg.vector_norm(target))
    print('Codec FP32 rewrite relative RMS',error,flush=True);assert error<1e-5,error
    module=module.half();inputs={k:v.half() for k,v in inputs.items()}
    begin=time.perf_counter()
    ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
    converter=TorchConverter().add_exported_program(ep,input_names=list(inputs),output_names=['hidden','next_keys','next_values'])
    program=converter.to_coreai();program.optimize();program.save_asset(a.output/'language.aimodel')
    fixture=a.output/'fixture';fixture.mkdir(exist_ok=True)
    for key,value in inputs.items():value.numpy().tofile(fixture/(key+'.f16'))
    target.numpy().tofile(fixture/'expected.f32')
    meta=dict(kind='moss-codec',stage=a.stage,group=a.group,robust_normalization=a.robust_normalization,folded_scales=not a.unfold_scales,active_positions=count,tokens=a.positions,
              layers=4,hidden_size=channels,expected_shape=list(target.shape),inputs={k:list(v.shape) for k,v in inputs.items()},
              authoring_relative_rms=error,export_seconds=time.perf_counter()-begin)
    (a.output/'probe.json').write_text(json.dumps(meta,indent=2)+'\n');print('Saved',meta,flush=True)


if __name__=='__main__':main()
