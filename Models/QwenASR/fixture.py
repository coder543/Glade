"""Capture unmodified Transformers stage outputs and autoregressive decisions."""
import argparse, json, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from reference import load, inputs, REPOSITORY, REVISION


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--processor',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--dtype',choices=['fp32','bf16'],default='fp32')
    p.add_argument('--language')
    p.add_argument('--layers-per-stage',type=int,default=7)
    a=p.parse_args(); torch.set_num_threads(2)
    a.output.mkdir(parents=True,exist_ok=True)
    model,processor=load(a.checkpoint,a.processor,
        dtype=torch.float32 if a.dtype=='fp32' else torch.bfloat16, device=a.device)
    pcm,sr=sf.read(a.audio,dtype='float32'); assert sr==16000 and pcm.ndim==1 and len(pcm)<=480000
    prepared=inputs(processor,pcm,a.language).to(a.device)
    prepared['input_features']=prepared['input_features'].to(model.dtype)
    tensors={}
    def save(name,value):
        value=value.detach().float().cpu().contiguous()
        tensors[name]=dict(shape=list(value.shape),path=name+'.f32')
        value.numpy().tofile(a.output/(name+'.f32'))
    save('features',prepared['input_features'])
    save('feature_mask',prepared['input_features_mask'])
    audio=model.get_audio_features(prepared['input_features'],prepared['input_features_mask'],return_dict=True)
    save('audio_output',audio.pooler_output)
    # Reconstruct the CNN's packed source inputs directly, before the 24 layers.
    tower=model.model.audio_tower
    features=prepared['input_features']; windows=features.shape[-1]//100
    x=features.view(1,128,windows,100).permute(0,2,1,3).reshape(windows,1,128,100)
    for layer in [tower.conv2d1,tower.conv2d2,tower.conv2d3]: x=torch.nn.functional.gelu(layer(x))
    x=tower.conv_out(x.permute(0,3,1,2).flatten(2))+tower.positional_embedding.positional_embedding[:13].to(model.dtype)
    valid=tower._post_cnn_length(prepared['input_features_mask'].view(windows,100).sum(-1).long())
    x=x[torch.arange(13,device=x.device)[None,:]<valid[:,None]]
    save('audio_input',x)
    embedding=model.get_input_embeddings()(prepared['input_ids'])
    embedding[prepared['input_ids']==model.config.audio_token_id]=audio.pooler_output
    save('embedding',embedding)
    boundaries=list(range(0,29,a.layers_per_stage)); assert boundaries[-1]==28
    handles=[]
    for first in boundaries[:-1]:
        def hook(module,args,index=first): save('text_'+str(index),args[0])
        handles.append(model.model.language_model.layers[first].register_forward_pre_hook(hook))
    result=model(**prepared,use_cache=True,logits_to_keep=1)
    for h in handles: h.remove()
    # The final norm's input is the unnormalized output of the last block.
    last=[]
    handle=model.model.language_model.norm.register_forward_pre_hook(lambda module,args:last.append(args[0]))
    result=model(**prepared,use_cache=True,logits_to_keep=1)
    handle.remove(); save('text_28',last[0]); save('first_logits',result.logits)
    for i,layer in enumerate(result.past_key_values.layers): save(f'key_{i}',layer.keys); save(f'value_{i}',layer.values)
    begin=time.perf_counter()
    generated=model.generate(**prepared,max_new_tokens=1024,do_sample=False)
    ids=generated[0,prepared['input_ids'].shape[-1]:].tolist()
    assert ids[-1] in model.config.eos_token_id, 'reference hit token cap'
    report=dict(repository=REPOSITORY,revision=REVISION,dtype=a.dtype,device=a.device,
        samples=len(pcm),input_ids=prepared['input_ids'][0].tolist(),generated_ids=ids,
        text=processor.decode(ids,return_format='transcription_only'),
        reference_seconds=time.perf_counter()-begin,stage_boundaries=boundaries,tensors=tensors)
    (a.output/'fixture.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ['tensors','input_ids','generated_ids']},flush=True)

if __name__=='__main__': main()
