"""First seven real Qwen layers: one/many static GPU entries vs dynamic decode.

Diagnostic assets only. ANE prefill is unchanged. Validate the math against the
qualified FP32 ANE layout, then preserve all three outputs for native checks.
"""
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, relative_rms
from graphs import Prefill, Decode as ANEDecode
from gpu import Decode, compress


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(2); a.output.mkdir(parents=True,exist_ok=True)
    assert not list(a.output.glob('*.aimodel')) and not (a.output/'manifest.json').exists(), 'use an unfinished or new probe directory'
    source,_=load(a.checkpoint,a.processor,dtype=torch.bfloat16,text_only=True,text_layer_limit=7)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    def tensor(name):
        spec=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape']))
    prefix=len(fixture['input_ids'])
    def arguments(batch,context):
        hidden=tensor('embedding')[0,-batch:].T[None,:,None,:].contiguous()
        positions=torch.tensor([prefix-17*i for i in range(batch)])
        cos,sin=source.model.language_model.rotary_emb(torch.zeros(batch,1,2048),positions[:,None])
        cos,sin=[x[:,0].T[None,:,None,:].contiguous().float() for x in [cos,sin]]
        mask=torch.full((1,context+1,batch,1),-40000.)
        keys=torch.zeros(1,7168,batch,context); values=torch.zeros_like(keys)
        for lane,count in enumerate(positions.tolist()):
            mask[:,:count,lane]=0; mask[:,context,lane]=0
            for index in range(7):
                for destination,kind in [(keys,'key'),(values,'value')]:
                    x=tensor(f'{kind}_{index}')[0].transpose(1,2).reshape(1024,prefix)
                    destination[0,index*1024:(index+1)*1024,lane,:count]=x[:,:count]
        return dict(hidden=hidden,cos=cos,sin=sin,mask=mask,keys=keys,values=values)
    inputs=arguments(4,512)
    module=Decode(source.model.language_model.layers).float().eval()
    ane=ANEDecode(Prefill(source.model.language_model.layers).float().eval().layers)
    for x,y in zip(module(**inputs),ane(**inputs)):
        assert relative_rms(x,y)<1e-4
    del ane; gc.collect()
    lane=torch.export.Dim('lanes',min=1,max=8)
    context=torch.export.Dim('context',min=256,max=8192)
    dynamic=({3:lane},{3:lane},{3:lane},{1:context+1,2:lane},
             {2:lane,3:context},{2:lane,3:context})
    # Check contexts beyond the original 512/1024 and unenumerated dimensions.
    cases=[]
    for batch,capacity in [(1,512),(2,777),(4,1024),(8,512),(1,4096),(1,8192)]:
        args=arguments(batch,capacity)
        expected=module(**args)
        label=f'b{batch}_c{capacity}'; files={}; outputs={}
        for key,value in args.items():
            path=f'{label}-{key}.f16';value.half().numpy().tofile(a.output/path)
            files[key]=dict(path=path,shape=list(value.shape))
        for key,value in zip(['hidden','keys','values'],expected):
            path=f'{label}-{key}-expected.f32';value.float().numpy().tofile(a.output/path)
            outputs[key]=dict(path=path,shape=list(value.shape))
        cases.append(dict(batch=batch,context=capacity,inputs=files,outputs=outputs))
        del args,expected;gc.collect()
    quantized=compress(module,inputs,'w8a16')
    inputs={k:v.half() for k,v in inputs.items()}
    report=[]
    for name,shapes in [('single',[(8,512)]),
                        ('many',[(b,c) for b in [1,2,4,8] for c in [512,1024,4096,8192]]),
                        ('dynamic',[(4,512)])]:
        converter=TorchConverter(); begin=time.perf_counter()
        for batch,capacity in shapes:
            args={k:v.half() for k,v in arguments(batch,capacity).items()}
            ep=torch.export.export(quantized,tuple(args.values()),
                dynamic_shapes=dynamic if name=='dynamic' else None).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep,entrypoint_name='decode' if name=='dynamic' else f'decode_{batch}_{capacity}',
                input_names=list(args),output_names=['hidden','keys','values'])
            del args,ep; gc.collect()
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/(name+'.aimodel'))
        report.append(dict(name=name,entries=len(shapes),export_seconds=time.perf_counter()-begin))
        print(report[-1],flush=True);del program,converter;gc.collect()
    (a.output/'manifest.json').write_text(json.dumps(dict(assets=report,cases=cases,
        scope='Seven of 28 source decoder layers; compiler/shape diagnostic, not complete ASR qualification.'),indent=2)+'\n')


if __name__=='__main__': main()
