"""Export first-stage controls to isolate prefill/decode weight residency.

These are diagnostic assets, not deployable ASR bundles. They use identical
source weights and the already-qualified math, without loading the whole model.
"""
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, relative_rms
from graphs import Prefill, Decode, compress


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(2); a.output.mkdir(parents=True,exist_ok=True)
    source,_=load(a.checkpoint,a.processor,dtype=torch.bfloat16,text_only=True,text_layer_limit=7)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    def tensor(name):
        spec=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape']))
    count=tensor('text_0').shape[1]
    hidden=torch.nn.functional.pad(tensor('text_0').transpose(1,2).unsqueeze(2),(0,512-count))
    cos,sin=source.model.language_model.rotary_emb(torch.zeros(1,1,512,128),torch.arange(512)[None])
    cos,sin=[x.transpose(1,2).unsqueeze(2).float() for x in (cos,sin)]
    mask=torch.where(torch.arange(512)[:,None]<=torch.arange(512)[None,:],0.,-40000.)[None,:,None,:]
    inputs=dict(hidden=hidden,cos=cos,sin=sin,mask=mask)
    prefill=Prefill(source.model.language_model.layers).float().eval()
    for layer in prefill.layers: layer.batch_qk_norm=True
    actual,_,_=prefill(**inputs)
    error=relative_rms(actual[...,:count],tensor('text_7').transpose(1,2).unsqueeze(2))
    assert error<1e-4,error
    prefill=compress(prefill,inputs,'w8a16'); inputs={k:v.half() for k,v in inputs.items()}
    decode_inputs=dict(hidden=torch.zeros(1,2048,1,8,dtype=torch.float16),
        cos=torch.ones(1,128,1,8,dtype=torch.float16),sin=torch.zeros(1,128,1,8,dtype=torch.float16),
        mask=torch.zeros(1,513,8,1,dtype=torch.float16),
        keys=torch.zeros(1,7168,8,512,dtype=torch.float16),values=torch.zeros(1,7168,8,512,dtype=torch.float16))
    decoder=Decode(Prefill(source.model.language_model.layers).float().eval().layers)
    for layer in decoder.layers: layer.batch_qk_norm=False
    decoder=compress(decoder,{k:v.float() for k,v in decode_inputs.items()},'w8a16')
    programs={}
    for name,module,args in [('prefill',prefill,inputs),('decode',decoder,decode_inputs)]:
        ep=torch.export.export(module,tuple(args.values())).run_decompositions(get_decomp_table())
        programs[name]=(ep,list(args))
    # Eager compression preserves the authored layer classes, allowing one
    # compressed layer bank to back both forward paths before conversion.
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode
    shared_prefill=Prefill(source.model.language_model.layers).float().eval()
    for layer in shared_prefill.layers:
        layer.batch_qk_norm=True; layer.mlp_scale=1/256; layer.down.weight.data*=256
    config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    config.set_module_type(torch.nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer=Quantizer(shared_prefill,config)
    quantizer.prepare(tuple(v.float() for v in inputs.values())).half()
    shared_prefill=quantizer.finalize().half()
    outputs=shared_prefill(**inputs); expected=prefill(**inputs)
    for x,y in zip(outputs,expected): assert relative_rms(x,y)<1e-3, 'eager prefill differs'
    ep=torch.export.export(shared_prefill,tuple(inputs.values())).run_decompositions(get_decomp_table())
    programs['prefill_shared']=(ep,list(inputs))
    shared_decoder=Decode(shared_prefill.layers)
    for layer in shared_decoder.layers: layer.batch_qk_norm=False
    outputs=shared_decoder(**decode_inputs); expected=decoder(**decode_inputs)
    for x,y in zip(outputs,expected): assert torch.equal(x,y), 'eager decode differs'
    ep=torch.export.export(shared_decoder,tuple(decode_inputs.values())).run_decompositions(get_decomp_table())
    programs['decode_shared']=(ep,list(decode_inputs))
    del source,actual,expected,outputs; gc.collect()
    report=[]
    for mode,names in [('prefill',['prefill']),('decode',['decode']),('combined',['prefill','decode']),
                       ('combined_shared',['prefill_shared','decode_shared'])]:
        start=time.perf_counter(); converter=TorchConverter()
        for name in names:
            ep,args=programs[name]
            converter.add_exported_program(ep,entrypoint_name=name.replace('_shared',''),input_names=args,output_names=['hidden','keys','values'])
        program=converter.to_coreai(); program.optimize(); program.save_asset(a.output/(mode+'.aimodel'))
        report.append(dict(mode=mode,seconds=time.perf_counter()-start,source_prefill_relative_rms=error))
        print(report[-1],flush=True)
        del program,converter; gc.collect()
    (a.output/'export.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
