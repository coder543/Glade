"""Silero's pinned 16-kHz model, recurrent state preserved across 32-ms frames.

Use coreai-models/.venv. Source weights and JIT reference live outside Git.
"""
import argparse
import asyncio
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import shutil
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

REVISION = '5cd7945676eb32225748052e2e6a0580e4686a08'

class Silero(nn.Module):
    def __init__(self, state, frames=16):
        super().__init__()
        self.frames = frames
        def conv(name, stride=1, padding=0):
            w=state[name+'.weight']
            layer=nn.Conv2d(w.shape[1],w.shape[0],(1,w.shape[2]),stride=(1,stride),padding=(0,padding),bias=name+'.bias' in state)
            layer.weight.data.copy_(w.unsqueeze(2))
            if layer.bias is not None: layer.bias.data.copy_(state[name+'.bias'])
            return layer
        self.stft=conv('stft_conv',128)
        self.encoder=nn.Sequential(conv('conv1',padding=1),nn.ReLU(),conv('conv2',2,1),nn.ReLU(),conv('conv3',2,1),nn.ReLU(),conv('conv4',padding=1),nn.ReLU())
        self.input=nn.Conv2d(128,512,1); self.recurrent=nn.Conv2d(128,512,1)
        for layer,name in [(self.input,'ih'),(self.recurrent,'hh')]:
            layer.weight.data.copy_(state['lstm_cell.weight_'+name][:,:,None,None])
            layer.bias.data.copy_(state['lstm_cell.bias_'+name])
        self.final=conv('final_conv')
    def forward(self,audio,h,c):
        # Explicit reflection indices avoid a runtime integer gather.
        audio=torch.cat([audio,torch.flip(audio[:,:,:,-65:-1],[-1])],dim=-1)
        spectrum=self.stft(audio)
        x=self.encoder(torch.sqrt(spectrum[:,:129].square()+spectrum[:,129:].square()))
        projected=self.input(x)
        result=[]
        for i in range(self.frames):
            gates=projected[i:i+1]+self.recurrent(h)
            a,b,g,o=torch.chunk(gates,4,dim=1)
            c=torch.sigmoid(b)*c+torch.sigmoid(a)*torch.tanh(g)
            h=torch.sigmoid(o)*torch.tanh(c)
            result.append(torch.sigmoid(self.final(torch.relu(h))))
        return torch.cat(result,dim=-1),h,c

async def verify(asset, windows, reference, output, compute):
    options=(SpecializationOptions.cpu_only() if compute == 'cpu' else
             SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    start=time.perf_counter(); model=await AIModel.load(asset,specialization_options=options)
    load=time.perf_counter()-start
    fn=model.load_function('main'); h=np.zeros((1,128,1,1),np.float16); c=h.copy()
    probabilities=[]; times=[]
    for batch in windows:
        start=time.perf_counter()
        out=await fn(dict(audio=NDArray(batch.astype(np.float16)),h=NDArray(h),c=NDArray(c)))
        h=out['next_h'].numpy(); c=out['next_c'].numpy()
        probabilities.extend(out['probability'].numpy().flatten().tolist()); times.append(time.perf_counter()-start)
    a=np.array(probabilities); b=np.array(reference)
    report=dict(revision=REVISION,compute=compute,load_seconds=load,seconds=sum(times),frames=len(a),max_error=float(abs(a-b).max()),mean_error=float(abs(a-b).mean()),threshold_disagreements=int(((a>=.5)!=(b>=.5)).sum()))
    print(json.dumps(report,indent=2)); (output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    np.save(output/'reference.npy',b); np.save(output/'ane.npy',a)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--audio',type=Path,required=True); p.add_argument('--frames',type=int,default=16); p.add_argument('--compute',choices=['cpu','ane'],default='cpu'); p.add_argument('--export-only',action='store_true'); args=p.parse_args()
    torch.set_num_threads(2); args.output.mkdir(parents=True,exist_ok=True)
    reference=torch.jit.load(str(args.source/'silero_vad.jit')).eval()._model
    source={}
    for name,tensor in reference.state_dict().items():
        name=name.replace('stft.forward_basis_buffer','stft_conv.weight').replace('decoder.rnn.','lstm_cell.').replace('decoder.decoder.2.','final_conv.')
        for i in range(4): name=name.replace(f'encoder.{i}.reparam_conv.',f'conv{i+1}.')
        source[name]=tensor
    model=Silero(source,args.frames).eval()
    import soundfile as sf
    pcm,rate=sf.read(args.audio,dtype='float32'); assert rate==16000 and pcm.ndim==1
    # Include silence and noise to exercise non-speech probabilities too.
    pcm=np.concatenate([np.zeros(16000,np.float32),np.random.default_rng(42).normal(0,.1,16000).astype(np.float32),pcm])
    pcm=np.pad(pcm,(64,(-len(pcm))%(512*args.frames)))
    windows=np.stack([pcm[i:i+576] for i in range(0,len(pcm)-64,512)])[:,None,None,:]
    batches=windows.reshape(-1,args.frames,1,1,576)
    reference=torch.jit.load(str(args.source/'silero_vad.jit')).eval()._model
    state=torch.zeros(2,1,128); probs=[]
    for window in windows:
        probability,state=reference(torch.from_numpy(window.reshape(1,576)),state); probs.extend(probability.flatten().tolist())
    h=torch.zeros(1,128,1,1); c=h.clone(); actual=[]
    for batch in batches:
        prob,h,c=model(torch.from_numpy(batch),h,c); actual.extend(prob.flatten().tolist())
    error=np.max(abs(np.array(actual)-probs)); print('Float32 reference max error',error,flush=True)
    assert error<1e-4
    model.half(); inputs=(torch.from_numpy(batches[0]).half(),torch.zeros_like(h).half(),torch.zeros_like(c).half())
    asset=args.output/'silero.aimodel'
    if not asset.exists():
        ep=torch.export.export(model,inputs).run_decompositions(get_decomp_table())
        program=TorchConverter().add_exported_program(ep,input_names=['audio','h','c'],output_names=['probability','next_h','next_c']).to_coreai()
        program.optimize(); program.save_asset(asset)
    shutil.copyfile(args.source/'LICENSE', args.output/'LICENSE')
    (args.output/'metadata.json').write_text(json.dumps(dict(format_version=1,model='silero-vad-16k',revision=REVISION,frames=args.frames,samples_per_frame=512,context=64),indent=2)+'\n')
    if not args.export_only: asyncio.run(verify(asset,batches,probs,args.output,args.compute))
if __name__=='__main__': main()
