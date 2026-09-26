"""Author bounded Cohere graphs and CPU decoder weights using public Core AI."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter,get_decomp_table
from reference import load,inputs as reference_inputs,REPOSITORY,REVISION
from ane import Encoder,Subsampling,compress

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--frames',type=int,default=448)
    p.add_argument('--layers-per-stage',type=int,default=12)
    p.add_argument('--precision',choices=['w8a16','fp16'],default='w8a16')
    p.add_argument('--only-stage',type=int,help='-1 subsampling, or encoder stage index')
    a=p.parse_args()
    assert 48%a.layers_per_stage==0 and a.frames%32==0
    torch.set_num_threads(2)
    a.output.mkdir(parents=True,exist_ok=True)
    model,processor=load(a.checkpoint,dtype=torch.bfloat16)
    pcm,sr=sf.read(a.audio,dtype='float32'); assert sr==16000 and pcm.ndim==1
    data=reference_inputs(processor,pcm)
    mel=data['input_features']; valid_frames=int(data['attention_mask'].sum())
    s=a.frames; frames=(valid_frames+7)//8
    assert mel.shape[1]<=s*8
    enc=model.model.encoder
    valid=torch.zeros(1,1,1,s); valid[...,:frames]=1
    x=torch.zeros(1,1,128,s*8); x[...,:mel.shape[1]]=mel.transpose(1,2).unsqueeze(1)
    masks=[(torch.arange(s*8//d)<(valid_frames+d-1)//d).float()[None,None,:,None] for d in (2,4,8)]
    position=enc.encode_positions(torch.zeros(1,s,1280))
    fullmask=valid.flatten().bool(); fullmask=(fullmask[:,None]&fullmask[None,:])[None,None]
    subs=Subsampling(enc.subsampling.float()).eval()
    hidden=subs(x,*masks)
    boundaries=list(range(0,49,a.layers_per_stage))
    metadata=dict(format='cohere-transcribe-coreai-v1',repository=REPOSITORY,revision=REVISION,
        frame_buckets=[s],stage_boundaries=boundaries,precision=a.precision,maximum_chunk_seconds=35,
        dither=processor.feature_extractor.dither,encoder_width=1280,decoder_width=1024,decoder_layers=8,
        vocabulary_size=16384,eos_id=3,decoder_max_positions=1024)
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    tok=processor.tokenizer
    (a.output/'vocabulary.json').write_text(json.dumps([tok.convert_ids_to_tokens(i) for i in range(16384)],ensure_ascii=False)+'\n')
    languages=['en','fr','de','es','it','pt','nl','pl','el','ar','ja','zh','vi','ko']
    (a.output/'prompts.json').write_text(json.dumps({l:processor.get_decoder_prompt_ids(l) for l in languages},indent=2)+'\n')
    processor.feature_extractor.mel_filters.numpy().tofile(a.output/'mel-filter.f32')
    torch.hann_window(400,periodic=False).numpy().tofile(a.output/'window.f32')
    mel.numpy().tofile(a.output/'reference-features.f32')
    layout,offset={},0
    with (a.output/'decoder.f32').open('wb') as f:
        weights={**{k:v for k,v in model.model.decoder.state_dict().items() if not k.startswith('proj.')},
            'head.weight':model.proj_out.weight,'head.bias':model.proj_out.bias}
        for name,t in weights.items():
            value=t.detach().float().contiguous().numpy()
            layout[name]=dict(offset=offset,count=value.size,shape=list(value.shape))
            f.write(value.tobytes()); offset+=value.size
    (a.output/'decoder.json').write_text(json.dumps(layout,indent=2)+'\n')
    # The graph runtime needs only these tables on the host. The complete CPU
    # decoder is an optional reference sidecar, not part of the ANE download.
    embedding_layout,offset={},0
    with (a.output/'embeddings.f32').open('wb') as f:
        for name in ['embed_tokens.weight','pos_emb.weight']:
            value=weights[name].detach().float().contiguous().numpy()
            embedding_layout[name]=dict(offset=offset,count=value.size,shape=list(value.shape))
            f.write(value.tobytes());offset+=value.size
    (a.output/'embeddings.json').write_text(json.dumps(embedding_layout,indent=2)+'\n')
    report=[]
    def export(name,module,inputs,expected):
        actual=module(**inputs)
        error=float(torch.linalg.vector_norm(actual[...,:frames]-expected[...,:frames])/torch.linalg.vector_norm(expected[...,:frames]))
        print(name,'FP32 relative RMS',error,flush=True)
        assert error<1e-4 and torch.isfinite(actual).all()
        module=compress(module,inputs,a.precision)
        inputs={k:v.half() for k,v in inputs.items()}
        begin=time.perf_counter()
        ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        program=TorchConverter().add_exported_program(ep,entrypoint_name=f'frames_{s}',input_names=list(inputs),output_names=['hidden']).to_coreai()
        program.optimize(); program.save_asset(a.output/(name+'.aimodel'))
        report.append(dict(stage=name,fp32_relative_rms=error,export_seconds=time.perf_counter()-begin))
        print('Saved',name,flush=True)
    if a.only_stage is None or a.only_stage==-1:
        export('subsampling',subs,dict(mel=x,mask1=masks[0],mask2=masks[1],mask3=masks[2]),hidden)
    enc.subsampling.bfloat16(); del subs
    for i,(start,stop) in enumerate(zip(boundaries,boundaries[1:])):
        sources=enc.layers[start:stop].float()
        expected=hidden.squeeze(2).transpose(1,2)
        for layer in sources: expected=layer(expected,attention_mask=fullmask,position_embeddings=position)
        projection=model.model.decoder.proj.float() if stop==48 else None
        if projection is not None: expected=projection(expected)
        expected=expected.transpose(1,2).unsqueeze(2)
        if a.only_stage is None or a.only_stage==i:
            module=Encoder(sources,s,projection).eval()
            export(f'encoder_{i}',module,dict(hidden=hidden,valid=valid),expected)
            del module
        sources.bfloat16(); hidden=expected; gc.collect()
    hidden.numpy().tofile(a.output/'reference-projected-padded.f32')
    (a.output/'export-report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
