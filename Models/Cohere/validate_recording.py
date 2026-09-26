"""Independent full-recording oracle with bounded FP32 encoder staging on MPS.

Only weight lifetimes change: every original layer evaluates each whole chunk.
The small autoregressive decoder uses the original Transformers CPU runtime.
"""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoderModelOutput
from reference import load,inputs as reference_inputs,REPOSITORY,REVISION

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--chunks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','mps'],default='mps')
    a=p.parse_args(); torch.set_num_threads(2)
    model,processor=load(a.checkpoint,dtype=torch.bfloat16)
    pcm,sr=sf.read(a.audio,dtype='float32'); assert sr==16000 and pcm.ndim==1
    plan=[list(map(int,line.split())) for line in a.chunks.read_text().splitlines()]
    cursor=0
    for start,n in plan: assert start==cursor and n>0; cursor+=n
    assert cursor==len(pcm)
    enc=model.model.encoder; chunks=[]
    subs=enc.subsampling.float().to(a.device)
    for i,(start,n) in enumerate(plan):
        data=reference_inputs(processor,pcm[start:start+n])
        mask=data['attention_mask'].to(a.device)
        x=subs(data['input_features'].to(a.device),mask).cpu()
        valid=enc._get_output_attention_mask(data['attention_mask'],target_length=x.shape[1])
        chunks.append(dict(hidden=x,valid=valid,ids=data['decoder_input_ids'],features=data['input_features'],attention_mask=data['attention_mask']))
    subs.cpu().bfloat16(); torch.mps.empty_cache() if a.device=='mps' else None
    begin=time.perf_counter()
    for first in range(0,48,12):
        layers=enc.layers[first:first+12].float().to(a.device)
        for i,c in enumerate(chunks):
            x=c['hidden'].to(a.device)
            position=enc.encode_positions(x)
            valid=c['valid'].to(a.device)
            mask=(valid[:,:,None]&valid[:,None,:])[:,None]
            for layer in layers: x=layer(x,attention_mask=mask,position_embeddings=position)
            c['hidden']=x.cpu()
        layers.cpu().bfloat16(); del x,layers; gc.collect()
        if a.device=='mps': torch.mps.empty_cache()
        print('Encoded layers',first+12,'elapsed',time.perf_counter()-begin,flush=True)
    model.model.decoder.float(); model.proj_out.float()
    results=[]
    for i,(c,(start,n)) in enumerate(zip(chunks,plan)):
        if len(chunks)==1:
            c['hidden'].numpy().tofile(a.output.with_suffix('.encoder.f32'))
        # Native forward regenerates the encoder mask from the exact input mask.
        ids=model.generate(encoder_outputs=ParakeetEncoderModelOutput(last_hidden_state=c['hidden'],attention_mask=c['valid'].int()),
            attention_mask=c['attention_mask'],decoder_input_ids=c['ids'],max_new_tokens=1014,do_sample=False,num_beams=1)
        ids=ids[0,c['ids'].shape[1]:].tolist()
        assert ids[-1]==3, 'Reference failed to reach EOS'
        text=processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
        results.append(dict(start_sample=start,sample_count=n,token_ids=ids[:-1],text=text))
        print('Decoded',i+1,'/',len(chunks),text[:80],flush=True)
        report=dict(repository=REPOSITORY,revision=REVISION,device=a.device,precision='float32',
            complete=len(results)==len(chunks),text=' '.join(r['text'] for r in results),chunks=results)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
