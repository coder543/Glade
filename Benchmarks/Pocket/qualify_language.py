"""Teacher-force real latents while accumulating each implementation's own KV history."""
import os
os.environ['USE_OS_COREAI']='1'
import argparse,asyncio,json,sys
from pathlib import Path
import numpy as np
import torch
from coreai.runtime import AIModel,ComputeUnitKind,SpecializationOptions,NDArray
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models/Pocket'))
from reference import load,relative
from export import rope,mask

async def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','source','tokenizer','voice','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--language',default='english');p.add_argument('--text',default='Hello and welcome.')
    p.add_argument('--frames',type=int,default=64)
    a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(42);torch.set_grad_enabled(False)
    original=load(a.checkpoint,a.source,a.tokenizer,a.language)
    from pocket_tts.modules.stateful_module import increment_steps
    from pocket_tts.models.text_chunking import prepare_text_prompt
    state=original.get_state_for_audio_prompt(a.voice)
    meta=json.loads((a.model/'metadata.json').read_text());capacity=meta['context_capacity'];q=meta['prefill_positions']
    prefix=meta['voice_prefix_positions'][a.voice.stem];original._expand_kv_cache(state,capacity)
    k=np.zeros((6,16,capacity,64),np.float16);v=k.copy()
    for i,s in enumerate(state.values()):
        k[i,:,:prefix]=s['cache'][0,0,:prefix].transpose(0,1).numpy()
        v[i,:,:prefix]=s['cache'][1,0,:prefix].transpose(0,1).numpy()
    model=await AIModel.load(str(a.model/'language.aimodel'),specialization_options=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    prefill=model.load_function('prefill');decode=model.load_function('decode')
    text,_=prepare_text_prompt(a.text,**meta['preprocessing'])
    ids=original.flow_lm.conditioner.prepare(text);embedding=original.flow_lm.conditioner(ids)
    assert ids.shape[1]<=q
    c,s=rope(q,prefix,64)
    inputs=dict(hidden=torch.nn.functional.pad(embedding.transpose(1,2).unsqueeze(2),(0,q-ids.shape[1])).half().numpy(),
        cos=c.half().numpy(),sin=s.half().numpy(),mask=mask(q,prefix,capacity).half().numpy(),keys=k,values=v,noise=np.zeros((1,32,1,q),np.float16))
    result=await prefill(inputs={n:NDArray(x) for n,x in inputs.items()})
    offset=prefix+ids.shape[1]
    k[:,:,prefix:offset]=result['next_keys'].numpy()[:,:,:ids.shape[1]]
    v[:,:,prefix:offset]=result['next_values'].numpy()[:,:,:ids.shape[1]]
    original.flow_lm.transformer(embedding,state);increment_steps(original.flow_lm,state,ids.shape[1])
    latent=original.flow_lm.bos_emb[None,None,:];actuals=[];expectations=[];eos_errors=[];steps=[]
    for step in range(a.frames):
        assert offset<capacity
        hidden=original.flow_lm.input_linear(latent);noise=torch.randn(1,32)*(.3**.5)
        c,s=rope(1,offset,64)
        inputs=dict(hidden=hidden.transpose(1,2).unsqueeze(2).half().numpy(),cos=c.half().numpy(),sin=s.half().numpy(),
            mask=mask(1,offset,capacity).half().numpy(),keys=k,values=v,noise=noise[:,:,None,None].half().numpy())
        result=await decode(inputs={n:NDArray(x) for n,x in inputs.items()})
        condition=original.flow_lm.backbone(hidden,torch.empty(1,0,1024),latent,state)[:,-1]
        expected=noise+original.flow_lm.flow_net(condition,torch.zeros(1,1),torch.ones(1,1),noise)
        eos=original.flow_lm.out_eos(condition)
        actual=torch.from_numpy(result['latent'].numpy().copy()).float().reshape_as(expected)
        actuals.append(actual);expectations.append(expected);eos_errors.append(abs(float(result['eos'].numpy().reshape(-1)[0])-float(eos[0,0])))
        steps.append(relative(actual,expected))
        k[:,:,offset:offset+1]=result['next_keys'].numpy();v[:,:,offset:offset+1]=result['next_values'].numpy()
        increment_steps(original.flow_lm,state,1);offset+=1;latent=expected[:,None,:]
    x=torch.cat(actuals);y=torch.cat(expectations)
    if not torch.isfinite(x).all():raise RuntimeError('Nonfinite latent prediction')
    report=dict(frames=a.frames,precision=meta['precision'],latent_relative_rms=relative(x,y),
        median_step_relative_rms=float(np.median(steps)),maximum_step_relative_rms=max(steps),
        maximum_eos_absolute_error=max(eos_errors),interpretation='Same source latent and noise at each step; own accumulated KV history. Not free-running waveform equivalence.')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':asyncio.run(main())
