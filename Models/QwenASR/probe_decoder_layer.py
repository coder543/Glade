"""Qualify real decoder layers at long capacities before full re-export."""
import argparse,json,gc
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter,get_decomp_table
from coreai_opt.quantization import Quantizer,QuantizerConfig,ModuleQuantizerConfig,ExecutionMode
from reference import load,relative_rms
from graphs import Prefill,Decode
from probe_attention import Head


class TiledDecode(Decode):
    def __init__(self,layers,style='tiled'):
        super().__init__(layers);self.style=style

    def attend(self,q,k,v,mask):
        scores=torch.matmul(k.permute(0,2,3,1),(q*(128**-0.5)).transpose(1,2)).transpose(1,2)+mask
        if self.style=='spatial':
            probability=scores.transpose(1,3).softmax(-1).transpose(1,3)
        elif self.style=='manual':
            numerator=torch.exp(scores-scores.amax(1,keepdim=True))
            probability=numerator/numerator.sum(1,keepdim=True)
        else:
            return Head(512)(q,k,v,mask)
        return torch.matmul(v.transpose(1,2),probability.transpose(1,2)).transpose(1,2)

    def forward(self,hidden,cos,sin,mask,keys,values):
        layer=self.layers[0]; n=layer.norm1(hidden)
        qs=layer.normalize_heads(layer.q(n),layer.qnorm,cos,sin)
        current_k=torch.cat(layer.normalize_heads(layer.k(n),layer.knorm,cos,sin),1)
        current_v=layer.v(n)
        ks=torch.cat([keys,current_k.transpose(2,3)],-1).split(128,1)
        vs=torch.cat([values,current_v.transpose(2,3)],-1).split(128,1)
        attended=torch.cat([self.attend(q.transpose(2,3),ks[i//2],vs[i//2],mask).transpose(2,3)
                            for i,q in enumerate(qs)],1)
        hidden=hidden+layer.out(attended)
        n=layer.norm2(hidden);gate=layer.gate(n)
        hidden=hidden+layer.down((gate/(1+torch.exp(-gate)))*(layer.up(n)*layer.mlp_scale))
        return hidden,current_k,current_v


class DiagnosticDecode(Decode):
    """Expose one head without changing the baseline computation of other heads."""
    def forward(self,hidden,cos,sin,mask,keys,values):
        layer=self.layers[0];n=layer.norm1(hidden)
        qs=layer.normalize_heads(layer.q(n),layer.qnorm,cos,sin)
        current_k=torch.cat(layer.normalize_heads(layer.k(n),layer.knorm,cos,sin),1)
        current_v=layer.v(n)
        ks=torch.cat([keys,current_k.transpose(2,3)],-1).split(128,1)
        vs=torch.cat([values,current_v.transpose(2,3)],-1).split(128,1)
        attended=[]
        for i,q in enumerate(qs):
            score=torch.matmul(ks[i//2].permute(0,2,3,1),(q.transpose(2,3)*layer.scale).transpose(1,2)).transpose(1,2)
            probability=(score+mask).softmax(1)
            value=torch.matmul(vs[i//2].transpose(1,2),probability.transpose(1,2)).transpose(1,2)
            if i==0: first_score,first_probability,first_value=score,probability,value
            attended.append(value.transpose(2,3))
        hidden=hidden+layer.out(torch.cat(attended,1))
        n=layer.norm2(hidden);gate=layer.gate(n)
        hidden=hidden+layer.down((gate/(1+torch.exp(-gate)))*(layer.up(n)*layer.mlp_scale))
        return hidden,current_k,current_v,first_score,first_probability,first_value


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--variants',nargs='+',choices=['baseline','split','tiled','spatial','manual','diagnostic'],default=['baseline','tiled'])
    p.add_argument('--capacities',nargs='+',type=int,default=[512,4095,4096,8192])
    p.add_argument('--layers',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
    assert 1<=a.layers<=28
    assert a.layers==1 or set(a.variants)<={'baseline','split'}
    source,_=load(a.checkpoint,a.processor,dtype=torch.bfloat16,text_only=True,text_layer_limit=a.layers)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    def tensor(name):
        s=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/s['path'],np.float32).reshape(s['shape']))
    prefix=len(fixture['input_ids'])
    hidden=tensor('embedding')[:,-1:].transpose(1,2).unsqueeze(2)
    cos,sin=source.model.language_model.rotary_emb(torch.zeros(1,1,2048),torch.tensor([[prefix]]))
    cos,sin=[x.transpose(1,2).unsqueeze(2).float() for x in [cos,sin]]
    def arguments(capacity):
        keys=torch.zeros(1,1024*a.layers,1,capacity);values=torch.zeros_like(keys)
        for index in range(a.layers):
            keys[:,index*1024:(index+1)*1024,:,:prefix]=tensor(f'key_{index}').transpose(2,3).reshape(1,1024,1,prefix)
            values[:,index*1024:(index+1)*1024,:,:prefix]=tensor(f'value_{index}').transpose(2,3).reshape(1,1024,1,prefix)
        mask=torch.full((1,capacity+1,1,1),-40000.);mask[:,:prefix]=0;mask[:,-1]=0
        return dict(hidden=hidden,cos=cos,sin=sin,mask=mask,keys=keys,values=values)
    module=Decode(Prefill(source.model.language_model.layers).float().layers)
    cases=[]
    for capacity in a.capacities:
        assert capacity>=prefix
        inputs=arguments(capacity);expected=module(**inputs)
        for name,value in inputs.items():value.half().numpy().tofile(a.output/f'c{capacity}-{name}.f16')
        expected[0].numpy().tofile(a.output/f'c{capacity}-expected.f32')
        cases.append(dict(capacity=capacity,inputs={name:dict(path=f'c{capacity}-{name}.f16',shape=list(value.shape)) for name,value in inputs.items()}))
    for layer in module.layers:layer.mlp_scale=1/256;layer.down.weight.data*=256
    config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    config.set_module_type(torch.nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
    q=Quantizer(module,config);q.prepare(tuple(arguments(512).values())).half();module=q.finalize().half()
    report=[]
    for variant in a.variants:
        converter=TorchConverter();authoring=(module if variant=='baseline' else
            Decode(module.layers,split_cache_attention=True) if variant=='split' else
            DiagnosticDecode(module.layers) if variant=='diagnostic' else TiledDecode(module.layers,variant))
        for case in cases:
            capacity=case['capacity'];inputs={n:v.half() for n,v in arguments(capacity).items()}
            expected=torch.from_numpy(np.fromfile(a.output/f'c{capacity}-expected.f32',np.float32).reshape(1,2048,1,1))
            outputs=authoring(**inputs);error=relative_rms(outputs[0],expected);assert error<0.05,error
            function=f'c{capacity}'
            ep=torch.export.export(authoring,tuple(inputs.values())).run_decompositions(get_decomp_table())
            names=['hidden','keys','values']+(['scores','probabilities','attended'] if variant=='diagnostic' else [])
            converter.add_exported_program(ep,entrypoint_name=function,input_names=list(inputs),output_names=names)
            spec=dict(asset=str((a.output/(variant+'.aimodel')).resolve()),function=function,inputs=case['inputs'],expected=f'c{capacity}-expected.f32',output_name='hidden',output_shape=[1,2048,1,1],active_positions=1)
            (a.output/f'{variant}-c{capacity}.json').write_text(json.dumps(spec,indent=2)+'\n')
            if variant=='diagnostic':
                for name,value in zip(names,outputs):
                    expected_file=f'{variant}-c{capacity}-{name}-torch.f32';value.float().numpy().tofile(a.output/expected_file)
                    detail=dict(spec,expected=expected_file,output_name=name,output_shape=list(value.shape),
                        active_positions=value.shape[-1],capture_path=f'{variant}-c{capacity}-{name}-native.f16')
                    (a.output/f'{variant}-c{capacity}-{name}.json').write_text(json.dumps(detail,indent=2)+'\n')
            report.append(dict(variant=variant,capacity=capacity,torch_fp16_relative_rms=error))
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/(variant+'.aimodel'))
        del program,converter;gc.collect()
    (a.output/'authoring.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
