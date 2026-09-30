"""Qualify five independent long-cache lanes and shared prefill projection layout."""
import argparse, gc, json
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode
from graphs import Prefill, ChunkedPrefill, PaddedBatchDecode
from reference import load, relative_rms


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
    source,_=load(a.checkpoint,a.processor,dtype=torch.bfloat16,text_only=True,text_layer_limit=7)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    def tensor(name):
        spec=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape']))
    context,block,lanes=4096,64,5
    prefill=ChunkedPrefill(Prefill(source.model.language_model.layers).float().layers,block)
    for layer in prefill.layers:
        layer.batch_qk_norm=True;layer.mlp_scale=1/256;layer.down.weight.data*=256
    mask=torch.full((1,context+block,1,block),-40000.)
    mask[:,context:]=torch.where(torch.arange(block)[:,None]<=torch.arange(block)[None,:],0.,-40000.)[None,:,None,:]
    cos,sin=source.model.language_model.rotary_emb(torch.zeros(1,1,2048),torch.arange(block)[None])
    first=dict(hidden=tensor('text_0')[:,:block].transpose(1,2).unsqueeze(2),
        cos=cos.transpose(1,2).unsqueeze(2),sin=sin.transpose(1,2).unsqueeze(2),mask=mask,
        keys=torch.zeros(1,7168,1,context),values=torch.zeros(1,7168,1,context))
    config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    config.set_module_type(torch.nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
    q=Quantizer(prefill,config);q.prepare(tuple(first.values())).half();prefill=q.finalize().half()
    decode=PaddedBatchDecode(prefill.layers,lanes,block)
    first={name:value.half() for name,value in first.items()}
    positions=[128,144,160,176,192]
    keys=torch.zeros(1,7168,lanes,context,dtype=torch.float16);values=torch.zeros_like(keys)
    hidden=torch.zeros(1,2048,1,block,dtype=torch.float16)
    cos=torch.ones(1,128,1,block,dtype=torch.float16);sin=torch.zeros_like(cos)
    mask=torch.full((1,context+1,lanes,1),-40000.,dtype=torch.float16);mask[:,-1]=0
    expected=[torch.zeros(1,2048,1,block),torch.zeros(1,7168,1,lanes),torch.zeros(1,7168,1,lanes)]
    for lane,pos in enumerate(positions):
        hidden[...,lane]=tensor('text_0')[:,pos].unsqueeze(2).half()
        c,s=source.model.language_model.rotary_emb(torch.zeros(1,1,2048),torch.tensor([[pos]]))
        cos[...,lane]=c.transpose(1,2).half();sin[...,lane]=s.transpose(1,2).half()
        mask[:,:pos,lane]=0
        expected[0][...,lane]=tensor('text_7')[:,pos].unsqueeze(2)
        for index in range(7):
            for destination,name,oracle in [(keys,'key',expected[1]),(values,'value',expected[2])]:
                source_values=tensor(f'{name}_{index}')
                destination[:,index*1024:(index+1)*1024,lane,:pos]=source_values[...,:pos,:].transpose(2,3).reshape(1,1024,pos).half()
                oracle[:,index*1024:(index+1)*1024,0,lane]=source_values[...,pos,:].reshape(1,1024)
    inputs=dict(hidden=hidden,cos=cos,sin=sin,mask=mask,keys=keys,values=values)
    actual=decode(**inputs)
    errors=[relative_rms(x,y) for x,y in zip(actual,expected)];assert max(errors)<0.06,errors
    converter=TorchConverter()
    for name,module,arguments in [('prefill',prefill,first),('decode_5',decode,inputs)]:
        ep=torch.export.export(module,tuple(arguments.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=name,input_names=list(arguments),output_names=['hidden','keys','values'])
    program=converter.to_coreai();program.optimize();program.save_asset(a.output/'shared.aimodel')
    specs={}
    for name,value in inputs.items():
        file=name+'.f16';value.numpy().tofile(a.output/file);specs[name]=dict(path=file,shape=list(value.shape))
    for name,value in zip(['hidden','keys','values'],expected):
        file=name+'-expected.f32';value.numpy().tofile(a.output/file)
        spec=dict(asset=str((a.output/'shared.aimodel').resolve()),function='decode_5',inputs=specs,
            output_name=name,output_shape=list(value.shape),active_positions=lanes,expected=file)
        (a.output/(name+'.json')).write_text(json.dumps(spec,indent=2)+'\n')
    (a.output/'authoring.json').write_text(json.dumps(dict(positions=positions,w8a16_relative_rms=errors),indent=2)+'\n')
    print('Shared batch control',errors,flush=True)
    del source,prefill,decode,program,converter;gc.collect()


if __name__=='__main__':main()
