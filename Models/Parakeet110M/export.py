"""Export original 110M weights as one shared TDT/CTC encoder and TDT predictor."""
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter,get_decomp_table
from Parakeet110M.reference import load,features,vocabulary,encode,tdt,ctc,REPOSITORY,REVISION
from Parakeet110M.ane import Subsampling,Encoder,Decoder
from Parakeet.ane import compress
from Parakeet.activation import replace_silu


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--frames',type=int,default=192)
    p.add_argument('--chunk-seconds',type=float,default=15.)
    p.add_argument('--relative-attention',choices=['full-fourier','sinusoidal'],default='full-fourier')
    p.add_argument('--precision',choices=['fp16','w8a16'],default='w8a16')
    p.add_argument('--accurate-silu',action='store_true')
    a=p.parse_args(); assert a.frames>0 and a.frames%32==0
    assert 1 <= a.chunk_seconds <= (a.frames*8-1)/100
    torch.set_num_threads(2); a.output.mkdir(parents=True,exist_ok=False)
    model,state=load(a.checkpoint); pcm,sr=sf.read(a.audio,dtype='float32'); assert sr==16000 and pcm.ndim==1
    pcm=pcm[:min(len(pcm),round(a.chunk_seconds*16000))]
    mel,valid=features(pcm,state); expected=encode(model,mel,valid); sp=vocabulary(a.checkpoint)
    references={}
    for mode,decode in [('tdt',tdt),('ctc',ctc)]:
        ids,starts,ends=decode(model,expected)
        references[mode]=dict(text=sp.decode(ids),token_ids=ids,starts=starts,ends=ends)
        print(mode,sp.decode(ids),flush=True)
    metadata=dict(format='parakeet-hybrid-coreai-v1',repository=REPOSITORY,revision=REVISION,
        frame_buckets=[a.frames],precision=a.precision,mel_bins=80,encoder_width=512,encoder_layers=17,
        decoder_layers=1,decoder_width=640,vocabulary_size=1025,blank_id=1024,durations=[0,1,2,3,4],
        maximum_symbols_per_frame=10,frame_seconds=.08,relative_attention=a.relative_attention,
        accurate_silu=a.accurate_silu,decoder_batches=[16,32,64,128])
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (a.output/'runtime.json').write_text(json.dumps(dict(chunk_seconds=a.chunk_seconds,encoder_concurrency=4,decoder_batch_size=128,cpu_decoder_max_batch_size=2,mode='tdt'),indent=2)+'\n')
    (a.output/'vocabulary.json').write_text(json.dumps([' ⁇ ' if sp.is_unknown(i) else '' if sp.is_control(i) else sp.id_to_piece(i) for i in range(1024)],ensure_ascii=False)+'\n')
    for name,key in [('mel-filter.f32','fb'),('window.f32','window')]: state['preprocessor.featurizer.'+key].numpy().tofile(a.output/name)
    lstm=model.decoder.lstm
    cpu=dict(embedding_gates=torch.nn.functional.linear(model.decoder.embedding.weight,lstm.weight_ih_l0,lstm.bias_ih_l0+lstm.bias_hh_l0),hh0=lstm.weight_hh_l0,
        project=model.decoder.decoder_projector.weight,project_bias=model.decoder.decoder_projector.bias,head=model.joint.head.weight,head_bias=model.joint.head.bias)
    offset=0; layout={}
    with (a.output/'decoder.f32').open('wb') as f:
        for name,tensor in cpu.items():
            value=tensor.detach().float().contiguous().numpy(); layout[name]=dict(offset=offset,count=value.size,shape=list(value.shape));f.write(value.tobytes());offset+=value.size
    (a.output/'decoder.json').write_text(json.dumps(layout,indent=2)+'\n')
    mel.numpy().tofile(a.output/'reference-features.f32'); model.encoder_projector(expected).numpy().tofile(a.output/'reference-encoder.f32')
    x=torch.zeros(1,1,80,a.frames*8);x[...,:mel.shape[1]]=mel.transpose(1,2).unsqueeze(1)
    masks=[(torch.arange(a.frames*8//d)<(mel.shape[1]+d-1)//d).float()[None,None,:,None] for d in [2,4,8]]
    subs=Subsampling(model).eval(); hidden=subs(x,*masks); mask=torch.zeros(1,1,1,a.frames);mask[...,:expected.shape[1]]=1
    report=dict(fixture_samples=len(pcm),input_frames=mel.shape[1],encoder_frames=expected.shape[1],references=references,stages=[])
    for name,inputs,module,outputs in [
        ('subsampling',dict(mel=x,mask1=masks[0],mask2=masks[1],mask3=masks[2]),subs,['hidden']),
        ('encoder',dict(hidden=hidden,valid=mask),Encoder(model,a.frames,a.relative_attention).eval(),['hidden','ctc_tokens'])]:
        if a.accurate_silu and name=='encoder': assert replace_silu(module)==51
        if name=='encoder':
            actual,ctc_ids=module(**inputs); target=model.encoder_projector(expected)
            error=float(torch.linalg.vector_norm(actual[...,:expected.shape[1]].squeeze(2).transpose(1,2)-target)/torch.linalg.vector_norm(target))
            assert error<1e-4,error
            assert ctc_ids.flatten()[:expected.shape[1]].tolist()==model.ctc_head(expected).argmax(-1).flatten().tolist()
            report['authoring_relative_rms']=error
        module=compress(module,inputs,a.precision);inputs={k:v.half() for k,v in inputs.items()}
        start=time.perf_counter(); converter=TorchConverter()
        ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=f'frames_{a.frames}',input_names=list(inputs),output_names=outputs)
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/(name+'.aimodel'))
        report['stages'].append(dict(name=name,export_seconds=time.perf_counter()-start)); print('Saved',name,flush=True)
        del module,ep,program,converter;gc.collect()
    decoder=Decoder(model).half().eval(); converter=TorchConverter()
    for batch in [16,32,64,128]:
        inputs={name:torch.zeros(1,c,1,batch).half() for name,c in [('gates',2560),('hidden',640),('cell',640),('prediction',640),('encoder',640),('update',1)]}
        ep=torch.export.export(decoder,tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=f'batch_{batch}',input_names=list(inputs),output_names=['hidden','cell','prediction','token','duration'])
    program=converter.to_coreai();program.optimize();program.save_asset(a.output/'decoder_batch.aimodel')
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print('Saved decoder and references',flush=True)

if __name__=='__main__': main()
