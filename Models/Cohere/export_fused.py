"""Memory-bounded encoder authoring; quantize one layer before loading the next.

Retains the full attention context and validates each rewrite in FP32, then
fuses the quantized layers into one public Core AI graph per requested stage.
"""
import argparse,gc,json,time
from pathlib import Path
import torch
from torch import nn
import soundfile as sf
from coreai_torch import TorchConverter,get_decomp_table
from reference import load,inputs as reference_inputs
from ane import Encoder,Subsampling,compress,linear

class FusedStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList()
    def forward(self,hidden,valid):
        for block in self.blocks:
            hidden=block(hidden,valid)
        return hidden

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--frames',type=int,default=448)
    p.add_argument('--layers-per-stage',type=int,default=48)
    a=p.parse_args();torch.set_num_threads(2)
    assert 48%a.layers_per_stage==0 and a.frames%32==0
    a.output.mkdir(parents=True,exist_ok=True)
    for file in a.base.iterdir():
        if file.name.startswith(('encoder_', 'subsampling')) or file.name in ['metadata.json','export-report.json']:continue
        if not (a.output/file.name).exists():(a.output/file.name).symlink_to(file.resolve())
    model,processor=load(a.checkpoint,dtype=torch.bfloat16);enc=model.model.encoder
    pcm,sr=sf.read(a.audio,dtype='float32'); assert sr==16000 and pcm.ndim==1
    data=reference_inputs(processor,pcm);mel=data['input_features']; validMel=int(data['attention_mask'].sum())
    s=a.frames;validFrames=(validMel+7)//8;assert mel.shape[1]<=s*8
    x=torch.zeros(1,1,128,s*8);x[...,:mel.shape[1]]=mel.transpose(1,2).unsqueeze(1)
    masks=[(torch.arange(s*8//d)<(validMel+d-1)//d).float()[None,None,:,None] for d in (2,4,8)]
    valid=(torch.arange(s)<validFrames).float()[None,None,None,:]
    fullmask=(valid.flatten().bool()[:,None]&valid.flatten().bool()[None,:])[None,None]
    position=enc.encode_positions(torch.zeros(1,s,1280))
    subs=Subsampling(enc.subsampling.float()).eval();hidden=subs(x,*masks)
    def export(module,inputs,name):
        begin=time.perf_counter()
        ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        program=TorchConverter().add_exported_program(ep,entrypoint_name=f'frames_{s}',input_names=list(inputs),output_names=['hidden']).to_coreai()
        program.optimize();program.save_asset(a.output/(name+'.aimodel'))
        print('Saved',name,time.perf_counter()-begin,flush=True)
    base=json.loads((a.base/'metadata.json').read_text())
    if base['frame_buckets']==[s]:
        if not (a.output/'subsampling.aimodel').exists():
            (a.output/'subsampling.aimodel').symlink_to((a.base/'subsampling.aimodel').resolve())
    else:
        inputs=dict(mel=x,mask1=masks[0],mask2=masks[1],mask3=masks[2])
        export(compress(subs,inputs,'w8a16'),{k:v.half() for k,v in inputs.items()},'subsampling')
    enc.subsampling.bfloat16();del subs
    stages=[]
    for stage,start in enumerate(range(0,48,a.layers_per_stage)):
        inputs=dict(hidden=hidden.clone().half(),valid=valid.half())
        fused=FusedStage().eval();errors=[]
        for i in range(start,start+a.layers_per_stage):
            source=enc.layers[i].float()
            module=Encoder([source],s).eval()
            expected=source(hidden.squeeze(2).transpose(1,2),attention_mask=fullmask,position_embeddings=position).transpose(1,2).unsqueeze(2)
            actual=module(hidden,valid)
            error=float(torch.linalg.vector_norm((actual-expected)[...,:validFrames])/torch.linalg.vector_norm(expected[...,:validFrames]))
            assert error<1e-4 and torch.isfinite(actual).all(),(i,error)
            errors.append(error)
            compressed=compress(module,dict(hidden=hidden,valid=valid),'w8a16')
            fused.blocks.append(compressed)
            hidden=expected;source.bfloat16()
            del module,compressed,actual;gc.collect()
            print('Layer',i+1,'FP32 RMS',error,flush=True)
        if start+a.layers_per_stage==48:
            projection=model.model.decoder.proj.float()
            head=Encoder([],s,projection).eval()
            expected=head(hidden,valid)
            head=compress(head,dict(hidden=hidden,valid=valid),'w8a16')
            fused.blocks.append(head);hidden=expected
        export(fused,inputs,f'encoder_{stage}')
        stages.append(dict(stage=stage,layer_relative_rms=errors));del fused;gc.collect()
    base['frame_buckets']=[s];base['stage_boundaries']=list(range(0,49,a.layers_per_stage))
    (a.output/'metadata.json').write_text(json.dumps(base,indent=2)+'\n')
    (a.output/'export-report.json').write_text(json.dumps(stages,indent=2)+'\n')
if __name__=='__main__':main()
