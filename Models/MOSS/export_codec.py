"""Export bounded four-layer codec groups, retaining ten-second causal history."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time
import torch
from coreai_torch import TorchConverter,get_decomp_table
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from codec_graphs import Group


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=64)
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    assert a.frames/12.5<=10,'Chunk duration must fit the native causal window'
    index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    def read(names):
        state={}
        for name in names:
            with safe_open(str(a.checkpoint/index[name]),framework='pt') as f:state[name]=f.get_tensor(name)
        return state
    resources=read([name for name in index if name.startswith('quantizer.') or
                   (name.startswith('decoder.') and '.transformer.' not in name)])
    save_file(resources,str(a.output/'resources.safetensors'));del resources
    rows=[];start=time.perf_counter()
    for stage,layers,channels,heads,window in [(0,32,1280,20,125),(2,12,768,12,250),(4,12,768,12,500),(6,12,768,12,1000)]:
        positions=a.frames*(2**(stage//2));context=[128,256,512,1024][stage//2]
        for group in range(layers//4):
            prefix=f'decoder.{stage}.transformer.layers.'
            names=[name for name in index if name.startswith(prefix) and
                   int(name[len(prefix):].split('.')[0]) in range(group*4,group*4+4)]
            module=Group(read(names),stage,group*4,4,heads,fold_scales=False).eval()
            source=load_file(str(a.fixture/f'stage-{stage}-group-{group}-input.safetensors'))['hidden']
            target=load_file(str(a.fixture/f'stage-{stage}-group-{group}-output.safetensors'))['hidden']
            valid=source.shape[1];assert valid<=positions
            angle=torch.arange(positions)[:,None]*torch.exp(torch.arange(32)*(-torch.log(torch.tensor(10000.))*2/64))[None]
            cos=angle.cos().repeat(1,2).T[None,:,None];sin=angle.sin().repeat(1,2).T[None,:,None]
            delta=torch.arange(positions)[None,:]-torch.arange(positions)[:,None]
            keep=(delta>=0)&(delta<window)&(torch.arange(positions)[:,None]<valid)
            mask=torch.cat([torch.full((context,positions),-40000.),torch.where(keep,0.,-40000.)],0)[None,:,None]
            inputs=dict(hidden=torch.nn.functional.pad(source.transpose(1,2).unsqueeze(2),(0,positions-valid)),
                cos=cos,sin=sin,mask=mask,keys=torch.zeros(1,channels*4,1,context),values=torch.zeros(1,channels*4,1,context))
            actual=module(**inputs)[0][...,:valid].transpose(1,3)[:,:,0]
            error=float(torch.linalg.vector_norm(actual-target)/torch.linalg.vector_norm(target))
            assert error<1e-5,(stage,group,error)
            module=module.half();inputs={key:value.half() for key,value in inputs.items()}
            ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter=TorchConverter().add_exported_program(ep,input_names=list(inputs),output_names=['hidden','next_keys','next_values'])
            program=converter.to_coreai();program.optimize()
            name=f'codec-{stage}-{group}'
            program.save_asset(a.output/(name+'.aimodel'))
            rows.append(dict(name=name,stage=stage,group=group,layers=4,channels=channels,heads=heads,
                             positions=positions,window=window,cache_capacity=context,authoring_relative_rms=error))
            print('Exported',name,'FP32 relative RMS',error,flush=True)
            del module,inputs,actual,target,source,program,converter,ep
            gc.collect()
    meta=dict(schema_version=1,model_family='moss_audio_tokenizer_decoder',precision='w16a16',
              repository='OpenMOSS-Team/MOSS-Audio-Tokenizer',revision='3cd226ba2947efa357ef453bcad111b6eafba782',
              sample_rate=24000,code_frame_rate=12.5,codebooks=32,codebook_size=1024,chunk_frames=a.frames,
              groups=rows,rotary_layout='paired_channels_reordered_to_halves',
              cache_policy='retain last window positions; omit padding; exact absolute rotary offsets',
              boundary_math='original FP32 CPU quantizer/projections; exact channel-to-time patching',
              export_seconds=time.perf_counter()-start)
    (a.output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    shutil.copy2(a.checkpoint/'config.json',a.output/'upstream-config.json')
    print('Export complete',meta['export_seconds'],flush=True)


if __name__=='__main__':main()
