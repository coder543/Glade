"""Size-focused Phonon bundle: original packed weights and ANE matmul graphs."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import soundfile as sf
import torch
from coreai_torch import TorchConverter,get_decomp_table

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Parakeet'))
from reference import load,features,encode,decode,vocabulary
from ane import Encoder,Subsampling
from external_weights import ExternalEncoder
from encoder_storage import write_encoder_records,weight_spec


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    metadata=json.loads((a.base/'metadata.json').read_text())
    assert metadata['repository']=='FermionResearch/Phonon-2'
    assert metadata['frame_buckets']==[448] and metadata['phonon_chunking']['maximum_seconds']==35
    a.output.mkdir(parents=True,exist_ok=False)
    metadata.update(precision='fp16',relative_attention='sinusoidal',
        encoder_stage_boundaries=list(range(0,25,4)),encoder_weight_storage='phonon-five-value-v1',
        decoder_graph_layout='batched-only')
    for key in ['palette_group_size','palette_vector_size']:metadata.pop(key,None)
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for name in ['subsampling.aimodel','decoder_batch.aimodel']:
        (a.output/name).symlink_to((a.base/name).resolve(strict=True),target_is_directory=True)
    for name in ['vocabulary.json','mel-filter.f32','window.f32','LICENSE','NOTICE',
                 'decoder.i6','decoder-packed.json','runtime.json']:
        shutil.copyfile(a.base/name,a.output/name)
    storage=dict(format='phonon-five-value-encoder-v1',tensors=write_encoder_records(a.checkpoint,a.output),stages={})
    model,state=load(a.checkpoint)
    pcm,rate=sf.read(a.audio,dtype='float32');assert rate==16000 and pcm.ndim==1
    pcm=pcm[:560000];mel,valid=features(pcm,state);capacity=448
    expected=encode(model,mel,valid);ids,times=decode(model,expected)
    x=torch.zeros(1,1,128,capacity*8);x[...,:mel.shape[1]]=mel.transpose(1,2).unsqueeze(1)
    masks=[((torch.arange(capacity*8//d)<(int(valid.sum())+d-1)//d).float()[None,None,:,None]) for d in [2,4,8]]
    hidden=Subsampling(model).eval()(x,*masks)
    mask=(torch.arange(capacity)<expected.shape[1]).float()[None,None,None,:]
    for stage,first in enumerate(range(0,24,4)):
        source=Encoder(model,capacity,start=first,stop=first+4,relative_attention='sinusoidal').eval()
        module=ExternalEncoder(source).eval()
        inputs=dict(hidden=hidden.half(),valid=mask.half())
        hidden=module(hidden,mask,*module.inputs())
        module=module.half()
        weights=module.inputs()
        specs=[weight_spec(name,first,t,i) for i,(name,t) in enumerate(zip(module.weight_names,weights))]
        storage['stages'][f'encoder_{stage}']=specs
        inputs.update({spec['input']:t for spec,t in zip(specs,weights)})
        ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter=TorchConverter();converter.add_exported_program(ep,entrypoint_name='frames_448',
            input_names=list(inputs),output_names=['hidden'])
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/f'encoder_{stage}.aimodel')
        print('Saved external encoder',stage,flush=True)
        del module,source,weights,inputs,ep,converter,program
        gc.collect()
    actual=hidden[...,:expected.shape[1]].squeeze(2).transpose(1,2)
    error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
    assert error<1e-4,error
    (a.output/'encoder-packed.json').write_text(json.dumps(storage,indent=2)+'\n')
    expected.numpy().tofile(a.output/'reference-encoder.f32')
    (a.output/'reference.json').write_text(json.dumps(dict(fixture_samples=len(pcm),
        encoder_frames=expected.shape[1],authoring_relative_rms=error,token_ids=ids,token_frames=times,
        text=vocabulary(a.checkpoint).decode(ids)),indent=2)+'\n')
    print('Full staged FP32 relative RMS',error,flush=True)


if __name__=='__main__':main()
