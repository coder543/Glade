"""Source-validated single-layer probes before committing to an 8B export."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from safetensors.torch import load_file
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

spec=importlib.util.spec_from_file_location('moss_shared_qwen',
    Path(__file__).resolve().parents[1]/'QwenForcedAligner/ane.py')
shared=importlib.util.module_from_spec(spec);sys.modules[spec.name]=shared;spec.loader.exec_module(shared)


class Prefill(nn.Module):
    def __init__(self,source,residual_scale=8):
        super().__init__();self.layer=shared.TextBlock(source)
        self.layer.batch_qk_norm=True
        self.layer.mlp_scale=1/256
        self.layer.down.weight.data*=256
        self.layer.norm1.epsilon/=residual_scale**2
        self.layer.norm2.epsilon/=residual_scale**2
        self.layer.out.weight.data/=residual_scale
        self.layer.down.weight.data/=residual_scale

    def forward(self,hidden,cos,sin,mask):
        return self.layer(hidden,cos,sin,mask)


class Decode(Prefill):
    def forward(self,hidden,cos,sin,mask,keys,values):
        return self.layer.cached(hidden,cos,sin,mask,keys,values)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--precision',choices=['fp16','w4a16','w8a16'],default='w4a16')
    p.add_argument('--mode',choices=['prefill','decode'],default='prefill')
    p.add_argument('--context',type=int,default=128)
    p.add_argument('--residual-scale',type=float,default=8)
    p.add_argument('--layout',choices=['ane','gpu'],default='ane')
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    if a.layout=='gpu' and a.mode!='decode':
        raise ValueError('The GPU-specific authoring probe currently supports decode only')
    config=Qwen3Config(**json.loads((a.checkpoint/'config.json').read_text())['language_config'])
    config._attn_implementation='eager'
    source=Qwen3DecoderLayer(config,0).float().eval()
    source.load_state_dict(load_file(str(a.fixture/'language-layer-0.safetensors')))
    reference=load_file(str(a.fixture/'prompt-reference.safetensors'))
    hidden=reference['embeddings'];count=hidden.shape[1]
    assert count<=a.tokens
    angles=torch.arange(a.tokens)[:,None]*torch.exp(
        torch.arange(0,128,2)*(-torch.log(torch.tensor(1000000.))/128))[None,:]
    cos=angles.cos().repeat(1,2);sin=angles.sin().repeat(1,2)
    mask=torch.where(torch.arange(count)[None,:]<=torch.arange(count)[:,None],0.,-40000.)[None,None]
    expected=source(hidden,attention_mask=mask,position_embeddings=(cos[:count][None],sin[:count][None]))
    if isinstance(expected,tuple):expected=expected[0]
    if a.mode=='decode':
        from transformers.cache_utils import DynamicCache
        cache=DynamicCache(config=config)
        source(hidden,attention_mask=mask,position_embeddings=(cos[:count][None],sin[:count][None]),
               past_key_values=cache)
        keys,values=cache.layers[0].keys,cache.layers[0].values
        last=hidden[:,-1:]
        offset=count
        expected=source(last,attention_mask=torch.zeros(1,1,1,count+1),
            position_embeddings=(cos[offset:offset+1][None],sin[offset:offset+1][None]),past_key_values=cache)
        if isinstance(expected,tuple):expected=expected[0]
        # Cache was extended by the source decode; use only the old prefix.
        keys=keys[:,:,:count];values=values[:,:,:count]
        if a.layout=='gpu':
            from gpu import Decode as GPUDecode
            module=GPUDecode(source,a.residual_scale).eval()
        else:module=Decode(source,a.residual_scale).eval()
        inputs=dict(hidden=last.transpose(1,2).unsqueeze(2),
            cos=cos[offset:offset+1].T[None,:,None],sin=sin[offset:offset+1].T[None,:,None],
            mask=torch.where(torch.arange(a.context+1)<count,0.,-40000.)[None,:,None,None],
            keys=F.pad(keys.permute(0,1,3,2).reshape(1,1024,1,count),(0,a.context-count)),
            values=F.pad(values.permute(0,1,3,2).reshape(1,1024,1,count),(0,a.context-count)))
        inputs['mask'][:,-1]=0
        count=1
    else:
        module=Prefill(source,a.residual_scale).eval()
        inputs=dict(hidden=F.pad(hidden.transpose(1,2).unsqueeze(2),(0,a.tokens-count)),
                    cos=cos.T[None,:,None],sin=sin.T[None,:,None],
                    mask=torch.where((torch.arange(a.tokens)[:,None]<=torch.arange(a.tokens)[None,:]) &
                        (torch.arange(a.tokens)[:,None]<count),0.,-40000.)[None,:,None])
    inputs['hidden']=inputs['hidden']/a.residual_scale
    expected=expected/a.residual_scale
    actual=module(**inputs)
    if isinstance(actual,tuple):actual=actual[0]
    actual=actual[...,:count].transpose(1,3)[:,:,0]
    rms=lambda x,y:float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y))
    authoring=rms(actual,expected);assert authoring<1e-5,authoring
    print('FP32 rewrite relative RMS',authoring,flush=True)
    if a.precision!='fp16':
        from coreai_opt.quantization import Quantizer,QuantizerConfig,ModuleQuantizerConfig,ExecutionMode
        config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
        preset=ModuleQuantizerConfig.presets.w4_per_block(block_size=64,axis=1) if a.precision=='w4a16' else ModuleQuantizerConfig.presets.w8(axis=0)
        config.set_module_type(nn.Conv2d,preset)
        config.set_module_type(nn.Linear,preset)
        quantizer=Quantizer(module,config);quantizer.prepare(tuple(inputs.values())).half()
        module=quantizer.finalize().half()
    else:module=module.half()
    inputs={k:v.half() for k,v in inputs.items()}
    started=time.perf_counter()
    program=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
    converter=TorchConverter().add_exported_program(program,input_names=list(inputs),
        output_names=['hidden','next_keys','next_values'] if a.mode=='decode' else ['hidden'])
    asset=converter.to_coreai();asset.optimize();asset.save_asset(a.output/'language.aimodel')
    fixture=a.output/'fixture';fixture.mkdir(exist_ok=True)
    for name,value in inputs.items():value.numpy().tofile(fixture/(name+'.f16'))
    expected.numpy().tofile(fixture/'expected.f32')
    metadata=dict(precision=a.precision,mode=a.mode,layout=a.layout,residual_scale=a.residual_scale,tokens=a.tokens,active_positions=count,
                  authoring_relative_rms=authoring,export_seconds=time.perf_counter()-started,
                  inputs={k:list(v.shape) for k,v in inputs.items()},
                  expected_shape=list(expected.shape),layers=1,hidden_size=4096,
                  parameter_count=sum(p.numel() for p in source.parameters()))
    (a.output/'probe.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Saved',metadata,flush=True)


if __name__=='__main__':main()
