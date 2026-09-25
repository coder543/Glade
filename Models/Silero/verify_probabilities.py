"""Compare native probabilities to the pinned official Float32 JIT model."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True);p.add_argument('--results',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1)
    model=torch.jit.load(str(args.source/'silero_vad.jit')).eval()._model
    audio,rate=sf.read(args.audio,dtype='float32');assert rate==16000 and audio.ndim==1
    audio=np.pad(audio,(64,(-len(audio))%512));state=torch.zeros(2,1,128);reference=[]
    for start in range(0,len(audio)-64,512):
        prob,state=model(torch.from_numpy(audio[start:start+576][None,:]),state)
        reference.append(prob.item())
    reference=np.array(reference);results={}
    for file in args.results:
        record=json.loads(file.read_text());a=np.array(record['probabilities']);assert len(a)==len(reference)
        results[file.name]=dict(max_error=float(abs(a-reference).max()),mean_error=float(abs(a-reference).mean()),
            disagreements_at_035=int(((a>=.35)!=(reference>=.35)).sum()),disagreements_at_05=int(((a>=.5)!=(reference>=.5)).sum()),frames=len(a))
    print(json.dumps(results,indent=2));args.output.write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
