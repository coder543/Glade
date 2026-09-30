"""Isolate long-cache ANE attention with real first-layer Qwen inputs.

No weights in these assets. Compare ordinary key-major attention with exact
global softmax reduced in bounded key tiles, without dropping any history.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, relative_rms
from graphs import TextBlock, attention


class Head(nn.Module):
    def __init__(self, tile=0):
        super().__init__(); self.tile=tile

    def forward(self, q, k, v, mask):
        if not self.tile: return attention(q,k,v,128**-0.5,mask)
        scores=[]; values=[]
        for first in range(0,k.shape[-1],self.tile):
            key=k[...,first:first+self.tile]
            score=torch.matmul(key.permute(0,2,3,1),(q*(128**-0.5)).transpose(1,2)).transpose(1,2)
            scores.append(score+mask[:,first:first+self.tile])
            values.append(v[...,first:first+self.tile])
        maximum=torch.cat([s.amax(1,keepdim=True) for s in scores],1).amax(1,keepdim=True)
        total=0; output=0
        for score,value in zip(scores,values):
            probability=torch.exp(score-maximum)
            total=total+probability.sum(1,keepdim=True)
            output=output+torch.matmul(value.transpose(1,2),probability.transpose(1,2)).transpose(1,2)
        return output/total


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']: p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
    source,_=load(a.checkpoint,a.processor,dtype=torch.bfloat16,text_only=True,text_layer_limit=1)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    def tensor(name):
        s=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/s['path'],np.float32).reshape(s['shape']))
    prefix=len(fixture['input_ids']);layer=TextBlock(source.model.language_model.layers[0]).float()
    hidden=tensor('embedding')[:,-1:].transpose(1,2).unsqueeze(2)
    cos,sin=source.model.language_model.rotary_emb(torch.zeros(1,1,2048),torch.tensor([[prefix]]))
    cos,sin=[x.transpose(1,2).unsqueeze(2).float() for x in [cos,sin]]
    n=layer.norm1(hidden)
    q=layer.normalize_heads(layer.q(n),layer.qnorm,cos,sin)[0]
    current_k=layer.normalize_heads(layer.k(n),layer.knorm,cos,sin)[0]
    current_v=layer.v(n)[:,:128]
    converter=TorchConverter();cases=[]
    for capacity in [512,1024,4096,8192]:
        k=torch.zeros(1,128,1,capacity+1);v=torch.zeros_like(k)
        k[...,:prefix]=tensor('key_0')[:,0].transpose(1,2).unsqueeze(2)
        v[...,:prefix]=tensor('value_0')[:,0].transpose(1,2).unsqueeze(2)
        k[...,-1:]=current_k;v[...,-1:]=current_v
        mask=torch.full((1,capacity+1,1,1),-40000.);mask[:,:prefix]=0;mask[:,-1]=0
        inputs=dict(q=q,k=k,v=v,mask=mask);expected=Head()(**inputs)
        inputs={name:value.half() for name,value in inputs.items()}
        files={}
        for name,value in inputs.items():
            path=f'{capacity}-{name}.f16';value.numpy().tofile(a.output/path)
            files[name]=dict(path=path,shape=list(value.shape))
        expected_file=f'{capacity}-expected.f32';expected.numpy().tofile(a.output/expected_file)
        for tile in [0,512]:
            module=Head(tile)
            fp32=module(**{name:value.float() for name,value in inputs.items()})
            fp16=module(**inputs)
            assert relative_rms(fp32,expected)<0.005
            assert relative_rms(fp16,expected)<0.01
            function=f'c{capacity}_tile{tile}'
            ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep,entrypoint_name=function,input_names=list(inputs),output_names=['hidden'])
            spec=dict(asset=str((a.output/'attention.aimodel').resolve()),function=function,
                inputs=files,expected=expected_file,output_name='hidden',output_shape=list(expected.shape),active_positions=1)
            (a.output/(function+'.json')).write_text(json.dumps(spec,indent=2)+'\n')
            cases.append(dict(function=function,torch_fp16_relative_rms=relative_rms(fp16,expected)))
    program=converter.to_coreai();program.optimize();program.save_asset(a.output/'attention.aimodel')
    (a.output/'authoring.json').write_text(json.dumps(cases,indent=2)+'\n')
    print(cases,flush=True)


if __name__=='__main__':main()
