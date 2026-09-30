"""FP32 teacher-forced parity for the new batched autoregressive cache design."""
import argparse,gc,json
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
from reference import load, relative_rms, REPOSITORY, REVISION
from graphs import Prefill,Decode,VocabularyHead


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--batches',type=int,nargs='+',default=[1,8])
    p.add_argument('--split-cache-attention',action='store_true')
    p.add_argument('--batch-decoder-qk-norm',action='store_true')
    p.add_argument('--vary-prefixes',action='store_true')
    p.add_argument('--compact-cache',action='store_true')
    p.add_argument('--context-buckets',type=int,nargs='+',default=[1024])
    p.add_argument('--prefix-length',type=int)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--gpu-decoder',action='store_true')
    a=p.parse_args(); torch.set_num_threads(2)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    spec=fixture['tensors']['embedding']
    embedding=torch.from_numpy(np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape']))
    if a.prefix_length:
        embedding=embedding.repeat(1,(a.prefix_length+embedding.shape[1]-1)//embedding.shape[1],1)[:,:a.prefix_length]
    model,processor=load(a.checkpoint,a.processor,text_only=True)
    gc.collect()
    language_model=model.model.language_model
    prefix=embedding.shape[1]; prefill=512
    assert 0<prefix<=prefill and a.context_buckets==sorted(set(a.context_buckets))
    records=[]
    for batch in a.batches:
        cache=DynamicCache(config=model.config.text_config)
        stride=min(17,max(1,(prefix-1)//batch))
        prefix_counts=[prefix-i*stride if a.vary_prefixes else prefix for i in range(batch)]
        valid=torch.arange(prefix)[None,:]<torch.tensor(prefix_counts)[:,None]
        language_model(inputs_embeds=embedding.repeat(batch,1,1)*valid[:,:,None],
            attention_mask=valid,past_key_values=cache,use_cache=True)
        # Varied tokens prevent independent lanes accidentally sharing state.
        token=torch.tensor([fixture['generated_ids'][0]+i for i in range(batch)])[:,None]
        captured={}; handles=[]
        boundaries=fixture['stage_boundaries']
        for first in boundaries[:-1]:
            def hook(module,args,index=first): captured[index]=args[0].clone()
            handles.append(language_model.layers[first].register_forward_pre_hook(hook))
        handles.append(language_model.norm.register_forward_pre_hook(lambda module,args:captured.__setitem__(28,args[0].clone())))
        for step in range(a.steps):
            context=next(n for n in a.context_buckets if n>=(max(prefix_counts)+step+1 if a.compact_cache else prefill+step+1))
            current=model.get_input_embeddings()(token)
            past_keys=[layer.keys.clone() for layer in cache.layers]
            past_values=[layer.values.clone() for layer in cache.layers]
            positions=torch.tensor(prefix_counts)[:,None]+step
            source=language_model(inputs_embeds=current,past_key_values=cache,use_cache=True,
                attention_mask=torch.cat([valid,torch.ones(batch,step+1,dtype=torch.bool)],1),position_ids=positions)
            cos,sin=language_model.rotary_emb(current,positions)
            cos,sin=[x[:,0].T[None,:,None,:] for x in (cos,sin)]
            mask=torch.full((1,context+1,batch,1),-40000.)
            for lane,count in enumerate(prefix_counts): mask[:,:count,lane]=0
            mask[:,context]=0
            for lane,count in enumerate(prefix_counts):
                history_start=count if a.compact_cache else prefill
                mask[:,history_start:history_start+step,lane]=0
            errors=[]; kv_errors=[]
            for stage,first in enumerate(boundaries[:-1]):
                stop=boundaries[stage+1]
                layers=Prefill(language_model.layers[first:stop]).layers
                for layer in layers: layer.batch_qk_norm=a.batch_decoder_qk_norm
                if a.gpu_decoder:
                    from gpu import Decode as GPUDecode
                    module=GPUDecode(language_model.layers[first:stop]).float().eval()
                else: module=Decode(layers,split_cache_attention=a.split_cache_attention)
                hidden=captured[first][:,0].T[None,:,None,:]
                keys=torch.zeros(1,(stop-first)*1024,batch,context); values=torch.zeros_like(keys)
                for local,index in enumerate(range(first,stop)):
                    k=past_keys[index].permute(1,3,0,2).reshape(1024,batch,-1)
                    v=past_values[index].permute(1,3,0,2).reshape(1024,batch,-1)
                    for lane,count in enumerate(prefix_counts):
                        keys[0,local*1024:(local+1)*1024,lane,:count]=k[:,lane,:count]
                        values[0,local*1024:(local+1)*1024,lane,:count]=v[:,lane,:count]
                    if step:
                        for lane,count in enumerate(prefix_counts):
                            history_start=count if a.compact_cache else prefill
                            keys[0,local*1024:(local+1)*1024,lane,history_start:history_start+step]=k[:,lane,prefix:]
                            values[0,local*1024:(local+1)*1024,lane,history_start:history_start+step]=v[:,lane,prefix:]
                actual,next_k,next_v=module(hidden,cos,sin,mask,keys,values)
                expected=captured[stop][:,0].T[None,:,None,:]
                error=relative_rms(actual,expected); assert error<1e-4,(batch,step,stage,error)
                for local,index in enumerate(range(first,stop)):
                    expected_k=cache.layers[index].keys[:,:,-1].flatten(1).T[None,:,None,:]
                    expected_v=cache.layers[index].values[:,:,-1].flatten(1).T[None,:,None,:]
                    for actual_kv,expected_kv in [(next_k,expected_k),(next_v,expected_v)]:
                        kv_error=relative_rms(actual_kv[:,local*1024:(local+1)*1024],expected_kv)
                        assert kv_error<1e-4,(batch,step,index,kv_error)
                        kv_errors.append(kv_error)
                errors.append(error)
                del module,keys,values,actual,next_k,next_v
            assert len(kv_errors)==2*len(language_model.layers), 'every layer and both KV outputs must be checked'
            if a.gpu_decoder:
                from gpu import VocabularyHead as GPUHead
                head=GPUHead(language_model.norm,model.lm_head)
            else: head=VocabularyHead(language_model.norm,model.lm_head)
            hidden=captured[28][:,0].T[None,:,None,:]
            values=head(hidden)[0,:,0]; part=values[:75].argmax(0)
            decision=part*2048+values[75+part,torch.arange(batch)].long()
            expected=model.lm_head(source.last_hidden_state).argmax(-1)[:,0]
            assert torch.equal(decision,expected)
            token=expected[:,None]
            record=dict(batch=batch,step=step,context=context,prefix_counts=prefix_counts,relative_rms=errors,
                kv_matrices_checked=len(kv_errors),maximum_kv_relative_rms=max(kv_errors),kv_parity=True,token_parity=True)
            records.append(record); print(record,flush=True)
        for handle in handles: handle.remove()
    a.output.write_text(json.dumps(dict(repository=REPOSITORY,revision=REVISION,cases=records),indent=2)+'\n')

if __name__=='__main__': main()
