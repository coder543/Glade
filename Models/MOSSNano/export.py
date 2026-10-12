"""Export original Nano weights and bounded ANE language/codec graphs."""
import argparse,base64,gc,json,sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sentencepiece import sentencepiece_model_pb2
from coreai_torch import TorchConverter,get_decomp_table
from reference import load,REPOSITORY,REVISION,CODEC_REPOSITORY,CODEC_REVISION
from graphs import Transformer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MOSS'))
from codec_graphs import Group,SplitProjection
from export_swift_resources import main as write_boundaries

def inputs(frames,capacity,layers):
    positions=torch.arange(frames)
    angles=positions[:,None]*torch.exp(torch.arange(32)*(-np.log(10000)*2/64))[None]
    cos,sin=[fn(angles).repeat(1,2).T[None,:,None] for fn in [torch.cos,torch.sin]]
    delta=positions[None,:]-positions[:,None]
    mask=torch.cat([torch.full((capacity,frames),-40000.),torch.where(delta>=0,0.,-40000.)],0)[None,:,None]
    return dict(hidden=torch.zeros(1,768,1,frames),cos=cos,sin=sin,mask=mask,
                keys=torch.zeros(1,layers*768,1,capacity),values=torch.zeros(1,layers*768,1,capacity))

def entry(converter,module,args,name):
    ep=torch.export.export(module,tuple(args.values())).run_decompositions(get_decomp_table())
    converter.add_exported_program(ep,entrypoint_name=name,input_names=list(args),output_names=['hidden','next_keys','next_values'])

def save(name,converter,directory):
    program=converter.to_coreai();program.optimize();program.save_asset(directory/(name+'.aimodel'))
    print('Exported',name,flush=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','codec','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',choices=['language','codec','all'],default='all')
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage in ['language','all']:
        model,tokenizer=load(a.checkpoint);state=model.state_dict()
        resources={};flat=[];offset=0
        for name in ['transformer.wte.weight']+[f'audio_embeddings.{i}.weight' for i in range(16)]:
            value=state[name].float().numpy().copy()
            resources[name]=dict(offset=offset,count=value.size,shape=list(value.shape))
            flat.append(value.reshape(-1));offset+=value.size
        np.concatenate(flat).astype('<f4').tofile(a.output/'embeddings.f32')
        (a.output/'embeddings.json').write_text(json.dumps(resources)+'\n')
        proto=sentencepiece_model_pb2.ModelProto();proto.ParseFromString((a.checkpoint/'tokenizer.model').read_bytes())
        assert proto.trainer_spec.model_type==2 and proto.trainer_spec.byte_fallback
        n=proto.normalizer_spec
        assert n.add_dummy_prefix and n.remove_extra_whitespaces and n.escape_whitespaces
        assert not proto.trainer_spec.treat_whitespace_as_suffix
        spec=dict(format='sentencepiece-bpe-v1',pieces=[dict(text=x.piece,score=x.score,type=x.type) for x in proto.pieces],
                  charsmap=base64.b64encode(n.precompiled_charsmap).decode(),added_special_tokens=['<unk>','<s>','</s>','<pad>'])
        (a.output/'tokenizer.json').write_text(json.dumps(spec,ensure_ascii=False)+'\n')
        for name,prefix,layers,functions,capacity in [('global','transformer',12,[('prefill',64),('decode',1)],1024),
                                                    ('local','local_transformer',1,[('main',1)],17)]:
            module=Transformer(state,prefix,layers).eval().half();converter=TorchConverter()
            for function,frames in functions:
                entry(converter,module,{k:v.half() for k,v in inputs(frames,capacity,layers).items()},function)
            save(name,converter,a.output)
            del module,converter;gc.collect()
        del state,model;gc.collect()
        metadata=dict(schema_version=1,model_family='mossNano',sample_rate=48000,channels=2,codebooks=16,
                      hidden_size=768,layers=12,heads=12,head_dimension=64,rope_theta=10000,
                      context_capacity=1024,prefill_capacity=64,local_capacity=17,
                      maximum_generated_frames=375,maximum_text_tokens=75,maximum_reference_frames=250,
                      do_sample=True,text_temperature=1.0,audio_temperature=.8,audio_top_k=25,audio_top_p=.95,audio_repetition_penalty=1.2,
                      preferred_compute_unit_kind='ane',repository=REPOSITORY,revision=REVISION,
                      sampling_source='https://github.com/OpenMOSS/MOSS-TTS-Nano/blob/8b7bcc9341b3b4ef3a3a58ba1338a7d85ff133eb/infer.py',
                      languages=['zh','en','de','es','fr','ja','it','he','ko','ru','fa','ar','pl','pt','cs','da','sv','hu','el','tr'],
                      codec_repository=CODEC_REPOSITORY,codec_revision=CODEC_REVISION)
        (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if a.stage in ['codec','all']:
        directory=a.output/'codec';directory.mkdir(exist_ok=True)
        config=json.loads((a.codec/'config.json').read_text())
        index=json.loads((a.codec/'model.safetensors.index.json').read_text())['weight_map']
        def read(names):
            result={}
            for name in names:
                with safe_open(str(a.codec/index[name]),framework='pt') as f:
                    canonical=name.replace('.self_attn.in_proj.weight','.self_attn.in_projs.0.weight').replace('.self_attn.out_proj.weight','.self_attn.out_projs.0.weight').replace('.ffn.0.weight','.linear1.weight').replace('.ffn.2.weight','.linear2.weight')
                    result[canonical]=f.get_tensor(name)
            return result
        save_file(read([n for n in index if n.startswith('quantizer.') or (n.startswith('decoder.') and '.transformer.' not in n)]),str(directory/'resources.safetensors'))
        rate=12.5;rows=[]
        for stage,spec in enumerate(config['decoder_kwargs']):
            if spec['module_type']=='PatchedPretransform':rate*=spec['patch_size'];continue
            prefix=f'decoder.{stage}.transformer.layers.'
            state=read([n for n in index if n.startswith(prefix)])
            count=spec['num_layers'];width=spec['d_model'];frames=16*round(rate/12.5)
            window=round(rate*spec['context_duration']);capacity=1<<(window-1).bit_length()
            module=Group(state,stage,0,count,spec['num_heads'],fold_scales=False).eval().half()
            for layer in module.layers:
                for key in ['qkv','out','up','down']:setattr(layer,key,SplitProjection(getattr(layer,key)))
            angles=torch.arange(frames)[:,None]*torch.exp(torch.arange(32)*(-np.log(10000)*2/64))[None]
            cos,sin=[fn(angles).repeat(1,2).T[None,:,None] for fn in [torch.cos,torch.sin]]
            delta=torch.arange(frames)[None,:]-torch.arange(frames)[:,None]
            mask=torch.cat([torch.full((capacity,frames),-40000.),torch.where((delta>=0)&(delta<window),0.,-40000.)],0)[None,:,None]
            args=dict(hidden=torch.zeros(1,width,1,frames),cos=cos,sin=sin,mask=mask,
                      keys=torch.zeros(1,width*count,1,capacity),values=torch.zeros(1,width*count,1,capacity))
            converter=TorchConverter();entry(converter,module,{k:v.half() for k,v in args.items()},'main')
            name=f'codec-{stage}-0';save(name,converter,directory)
            rows.append(dict(name=name,stage=stage,group=0,layers=count,channels=width,heads=spec['num_heads'],positions=frames,window=window,cache_capacity=capacity))
            del state,module,converter;gc.collect()
        metadata=dict(schema_version=3,model_family='moss_audio_tokenizer_decoder',sample_rate=48000,channels=2,
                      downsample_rate=3840,code_frame_rate=12.5,codebooks=16,codebook_size=1024,chunk_frames=16,
                      initial_patch_size=4,groups=rows,preferred_compute_unit_kind='ane',
                      repository=CODEC_REPOSITORY,revision=CODEC_REVISION,precision='w16a16')
        (directory/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        sys.argv=['export_swift_resources','--codec',str(directory)];write_boundaries()

if __name__=='__main__':main()
