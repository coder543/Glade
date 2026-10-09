"""Teacher-forced real latents: streaming tails, KV window and batching parity."""
import os
os.environ['USE_OS_COREAI']='1'
import argparse,asyncio,json,sys
from pathlib import Path
import numpy as np
import torch
from coreai.runtime import AIModel,ComputeUnitKind,SpecializationOptions,NDArray
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models/Pocket'))
from reference import load
from export import rope,mask

async def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','source','tokenizer','voice','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',choices=['ane','gpu','cpu'],default='ane');a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(42)
    original=load(a.checkpoint,a.source,a.tokenizer)
    from pocket_tts.modules.stateful_module import init_states,increment_steps
    state=original.get_state_for_audio_prompt(a.voice);original._expand_kv_cache(state,512)
    ids=original.flow_lm.conditioner.prepare('Hello, this is a test of speech synthesis on the Apple Neural Engine.')
    original._run_flow_lm_and_increment_step(state,text_tokens=ids)
    latents=[];latent=torch.full((1,1,32),float('nan'))
    with torch.no_grad():
        for _ in range(32):
            latent,_=original._run_flow_lm_and_increment_step(state,backbone_input_latents=latent)
            latents.append(latent)
    sequence=torch.cat(latents,1)
    options=SpecializationOptions.cpu_only() if a.device=='cpu' else SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine() if a.device=='ane' else ComputeUnitKind.gpu())
    model=await AIModel.load(str(a.model/'codec.aimodel'),specialization_options=options)
    metadata=json.loads((a.model/'metadata.json').read_text());rows=[];native_wave=None;core_wave=None
    with torch.no_grad():
        for batch in metadata['codec_batches']:
            function=model.load_function('main' if batch==1 else 'batch_'+str(batch))
            native=init_states(original.mimi,1,1024)
            k=np.zeros((2,8,256,64),np.float16);v=k.copy();past=0;offset=0
            convolution=np.zeros((1,sum(r['count'] for r in metadata['codec_state_layout']),1,1),np.float16)
            actuals=[];expectations=[]
            for start in range(0,32,batch):
                current=sequence[:,start:start+batch];positions=batch*16
                c,s=rope(positions,offset,64)
                inputs=dict(latent=current.transpose(1,2).unsqueeze(2).half().numpy(),cos=c.half().numpy(),sin=s.half().numpy(),
                    mask=mask(positions,past,256,250).half().numpy(),keys=k,values=v,state=convolution)
                result=await function(inputs={n:NDArray(x) for n,x in inputs.items()})
                pcm=result['pcm'].numpy().astype(np.float32).reshape(-1);actuals.append(pcm)
                nk=result['next_keys'].numpy();nv=result['next_values'].numpy()
                newk=np.concatenate([k[:,:,:past],nk],2)[:,:,-256:];newv=np.concatenate([v[:,:,:past],nv],2)[:,:,-256:]
                past=newk.shape[2];k[:,:,:past]=newk;v[:,:,:past]=newv
                convolution=result['next_state'].numpy();offset+=positions
                expected=original.mimi.decode_from_latent(current*original.flow_lm.emb_std+original.flow_lm.emb_mean,native)
                increment_steps(original.mimi,native,positions);expectations.append(expected.numpy().reshape(-1))
            actual=np.concatenate(actuals);expected=np.concatenate(expectations)
            if not np.isfinite(actual).all():raise RuntimeError('Nonfinite streamed codec output')
            def relative(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-10))
            row=dict(batch=batch,samples=len(actual),source_relative_rms=relative(actual,expected))
            if native_wave is None:native_wave=expected;core_wave=actual
            else:row.update(source_batching_relative_rms=relative(expected,native_wave),coreai_batching_relative_rms=relative(actual,core_wave))
            rows.append(row);print(row,flush=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':asyncio.run(main())
