"""Qualify an encoder section whose original weights are runtime tensor inputs."""
import argparse
import json
from pathlib import Path
import sys
import soundfile as sf
import torch
from coreai_torch import TorchConverter,get_decomp_table

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Parakeet'))
from reference import load,features
from ane import Encoder,Subsampling
from external_weights import ExternalEncoder


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--layers',type=int,default=4)
    a=p.parse_args();torch.set_num_threads(2)
    a.output.mkdir(parents=True,exist_ok=False)
    model,state=load(a.checkpoint)
    pcm,rate=sf.read(a.audio,dtype='float32');assert rate==16000 and pcm.ndim==1
    mel,valid=features(pcm[:560000],state);capacity=448
    x=torch.zeros(1,1,128,capacity*8);x[...,:mel.shape[1]]=mel.transpose(1,2).unsqueeze(1)
    masks=[((torch.arange(capacity*8//d)<(int(valid.sum())+d-1)//d).float()[None,None,:,None]) for d in [2,4,8]]
    hidden=Subsampling(model).eval()(x,*masks)
    active=(int(valid.sum())+7)//8
    mask=(torch.arange(capacity)<active).float()[None,None,None,:]
    source=Encoder(model,capacity,stop=a.layers,relative_attention='sinusoidal').eval()
    expected=source(hidden,mask)
    module=ExternalEncoder(source).eval()
    actual=module(hidden,mask,*module.inputs())
    error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
    assert error<1e-5,error
    module=module.half()
    inputs={'hidden':hidden.half(),'valid':mask.half()}
    inputs.update({f'weight_{i}':v for i,v in enumerate(module.inputs())})
    ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
    converter=TorchConverter();converter.add_exported_program(ep,input_names=list(inputs),output_names=['output'])
    program=converter.to_coreai();program.optimize();program.save_asset(a.output/'model.aimodel')
    for n,t in inputs.items():t.numpy().tofile(a.output/(n+'.f16'))
    expected.numpy().tofile(a.output/'expected.f32')
    (a.output/'manifest.json').write_text(json.dumps(dict(asset=str(a.output/'model.aimodel'),
        inputs={n:dict(path=n+'.f16',shape=list(t.shape)) for n,t in inputs.items()},expected='expected.f32',
        active_positions=active,output_shape=list(expected.shape),flops=0,
        source_relative_rms=error,weight_names=module.weight_names),indent=2)+'\n')
    print('Exported external weights; FP32 relative RMS',error,flush=True)


if __name__=='__main__':main()
