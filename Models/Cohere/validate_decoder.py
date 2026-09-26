"""Compare the complete cached graph step against native teacher forcing."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from reference import load
from decoder import DecoderStep,CrossProjection

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(2)
    model,_=load(a.checkpoint,dtype=torch.bfloat16)
    model.model.decoder.float(); model.proj_out.float()
    report=json.loads((a.reference/'reference.json').read_text())
    source=torch.from_numpy(np.fromfile(a.reference/'encoder.f32',np.float32).reshape(1,-1,1280))
    valid=torch.arange(source.shape[1])[None,:]<report['valid_encoder_frames']
    ids=torch.tensor([report['prompt_ids']+report['token_ids'][:8]])
    expected=model.proj_out(model.model.decoder(input_ids=ids,encoder_hidden_states=source,
        encoder_attention_mask=valid,use_cache=False).last_hidden_state)
    encoded=model.model.decoder.proj(source).transpose(1,2).unsqueeze(2)
    cross=CrossProjection(model).eval(); step=DecoderStep(model).eval()
    ck,cv=cross(encoded); k=torch.zeros(1,8192,1,256); v=k.clone()
    mask=(1-valid.float())[:, :,None,None]*-40000
    actual=[]
    for i,token in enumerate(ids[0]):
        x=(model.model.decoder.embed_tokens(token)+model.model.decoder.pos_emb(torch.tensor(i)))[None,:,None,None]
        write=torch.zeros(1,1,1,256); write[:,:,:,i]=1
        sm=(torch.arange(256)>i).float()[None,:,None,None]*-40000
        k,v,decision=step(x,k,v,ck,cv,write,sm,mask)
        scores=decision[0,:8,0,0]; indices=decision[0,8:,0,0]
        partition=int(scores.argmax()); actual.append(partition*2048+int(indices[partition]))
    tokens=expected.argmax(-1)[0].tolist()
    assert actual==tokens,(actual,tokens)
    result=dict(teacher_forced_positions=len(tokens),matching_tokens=len(tokens),expected=tokens,actual=actual)
    a.output.write_text(json.dumps(result,indent=2)+'\n'); print(result)
if __name__=='__main__':main()
