"""Export source-validated explicit-cache Pocket TTS graphs with public Core AI."""
import argparse,gc,json,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from coreai_torch import TorchConverter,get_decomp_table
from reference import load,relative,REPOSITORY,REVISION,SOURCE_REVISION,TOKENIZER_REVISION,VOICE_REVISION
from graphs import LanguageModel,Codec

def rope(count,offset,dim):
    angles=(torch.arange(count)+offset)[:,None]*torch.exp(torch.arange(dim//2)*(-np.log(10000)*2/dim))[None,:]
    return angles.cos()[None,None],angles.sin()[None,None]

def mask(count,past,capacity,context=None):
    keys=torch.cat([torch.arange(capacity),torch.arange(count)+past])
    valid=torch.cat([torch.arange(capacity)<past,torch.ones(count,dtype=torch.bool)])
    delta=(torch.arange(count)+past)[:,None]-keys[None,:]
    keep=valid[None,:] & (delta>=0)
    if context is not None:keep=keep & (delta<context)
    return torch.where(keep,0.,-10000.)[None,None]

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','source','tokenizer','voice','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--language',choices=['english','french','german','portuguese','italian','spanish','dutch'],default='english')
    p.add_argument('--extra-voices',type=Path,nargs='*',default=[])
    p.add_argument('--context',type=int,default=512);p.add_argument('--prefill',type=int,default=32)
    p.add_argument('--precision',choices=['fp16','w8a16'],default='w8a16',help='Language weights; codec stays FP16')
    p.add_argument('--attention-layout',choices=['batched','headwise'],default='batched')
    p.add_argument('--gpu-language',action='store_true')
    p.add_argument('--codec-batches',type=int,nargs='+',default=[1,2,4,8])
    p.add_argument('--normalization',choices=['fp32','fp16'],default='fp16')
    p.add_argument('--codec-activation-precision',choices=['fp32','fp16'],default='fp16')
    p.add_argument('--stage',choices=['all','language','codec','resources'],default='all')
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(42)
    from graphs import TransformerBlock
    TransformerBlock.headwise=a.attention_layout=='headwise'
    from graphs import Norm
    Norm.fp32_statistics=a.normalization=='fp32'
    from graphs import Activation
    Activation.fp32_elu=a.codec_activation_precision=='fp32'
    if a.gpu_language:
        global LanguageModel
        from gpu import LanguageModel
    a.output.mkdir(parents=True,exist_ok=True);fixture=a.output/'fixture';fixture.mkdir(exist_ok=True)
    model=load(a.checkpoint,a.source,a.tokenizer,a.language)
    from pocket_tts.utils.config import load_config
    config=load_config(a.source/f'pocket_tts/config/{a.language}.yaml')
    preprocessing=dict(pad_with_spaces_for_short_inputs=config.pad_with_spaces_for_short_inputs,
        remove_semicolons=config.remove_semicolons,append_terminal_punctuation=config.append_terminal_punctuation,
        capitalize_first_letter=config.capitalize_first_letter,replace_characters=config.replace_characters)
    from pocket_tts.modules.stateful_module import init_states,increment_steps
    from pocket_tts.models.text_chunking import prepare_text_prompt
    from pocket_tts.models.model_state import _import_model_state
    state=_import_model_state(a.voice,torch.device('cpu'))
    prefix=int(next(iter(state.values()))['offset'][0]);print('Voice prefix',prefix,flush=True)
    model._expand_kv_cache(state,a.context)
    lm=LanguageModel(model.flow_lm).eval();codec=Codec(model.mimi,model.flow_lm).eval()
    rows=[]
    def export(name,module,inputs,outputs,converter,entry='main'):
        if name=='language' and a.precision=='w8a16':
            from coreai_opt.quantization import Quantizer,QuantizerConfig,ModuleQuantizerConfig,ExecutionMode
            config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
            config.set_module_type(torch.nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
            config.set_module_type(torch.nn.Linear,ModuleQuantizerConfig.presets.w8(axis=0))
            quantizer=Quantizer(module.float(),config)
            quantizer.prepare(tuple(inputs.values())).half();module=quantizer.finalize().half()
        module=module.half();arguments={k:v.half() for k,v in inputs.items()}
        begin=time.perf_counter()
        ep=torch.export.export(module,tuple(arguments.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=entry,input_names=list(inputs),output_names=outputs)
        row=dict(asset=name,function=entry,inputs={},outputs={})
        for k,v in arguments.items():
            path=name+'-'+entry+'-'+k+'.f16';v.numpy().tofile(fixture/path)
            row['inputs'][k]=dict(path=path,shape=list(v.shape))
        rows.append(row);print('Authored',name,entry,time.perf_counter()-begin,flush=True)
        del ep;gc.collect();return row
    text=dict(english='Hello, welcome to Glade.',french='Bonjour et bienvenue.',german='Hallo und willkommen.',portuguese='Olá e bem-vindo.',italian='Ciao e benvenuto.',spanish='Hola y bienvenido.',dutch='Hallo en welkom.')[a.language]
    prepared,after=prepare_text_prompt(text,**preprocessing)
    ids=model.flow_lm.conditioner.prepare(prepared)
    assert ids.shape[1]<=a.prefill,ids.shape
    def caches(states,layers,capacity,heads):
        k=torch.zeros(layers,heads,capacity,64);v=k.clone()
        for i,s in enumerate(states.values()):
            n=min(int(s['offset'][0]),s['cache'].shape[2],capacity)
            k[i,:,:n]=s['cache'][0,0,:n].transpose(0,1)
            v[i,:,:n]=s['cache'][1,0,:n].transpose(0,1)
        return k,v
    if a.stage in ['all','resources']:
        table=model.flow_lm.conditioner.embed.weight
        table.half().numpy().tofile(a.output/'embeddings.f16')
        model.flow_lm.input_linear.weight.numpy().tofile(a.output/'input-projection.f32')
        model.flow_lm.bos_emb.numpy().tofile(a.output/'bos.f32')
        vk,vv=caches(state,6,prefix,16)
        vk.half().numpy().tofile(a.output/(a.voice.stem+'-keys.f16'));vv.half().numpy().tofile(a.output/(a.voice.stem+'-values.f16'))
        for path in a.extra_voices:
            extra=_import_model_state(path,torch.device('cpu'))
            n=int(next(iter(extra.values()))['offset'][0])
            ek,ev=caches(extra,6,n,16)
            ek.half().numpy().tofile(a.output/(path.stem+'-keys.f16'));ev.half().numpy().tofile(a.output/(path.stem+'-values.f16'))
        shutil.copy2(a.tokenizer,a.output/'tokenizer.json')
    if a.stage in ['all','language']:
        k,v=caches(state,6,a.context,16);cos,sin=rope(a.prefill,prefix,64)
        embeddings=model.flow_lm.conditioner(ids).transpose(1,2).unsqueeze(2)
        inputs=dict(hidden=F.pad(embeddings,(0,a.prefill-ids.shape[1])),cos=cos,sin=sin,
            mask=mask(a.prefill,prefix,a.context),keys=k,values=v,noise=torch.zeros(1,32,1,a.prefill))
        actual=lm(**inputs)
        original=model.flow_lm.transformer(model.flow_lm.conditioner(ids),state)
        expected=model.flow_lm.out_norm(original).transpose(1,2).unsqueeze(2)
        error=relative(actual[0][...,:ids.shape[1]],expected);assert error<1e-5,error
        increment_steps(model.flow_lm,state,ids.shape[1]);print('Prefill FP32 relative RMS',error,flush=True)
        converter=TorchConverter();row=export('language',lm,inputs,['condition','eos','next_keys','next_values'],converter,'prefill')
        row['outputs']['condition']=dict(path='prefill-expected.f32',shape=list(actual[0].shape),active_positions=ids.shape[1])
        actual[0].numpy().tofile(fixture/'prefill-expected.f32')
        lm=LanguageModel(model.flow_lm).eval();lm.prefill=False
        offset=prefix+ids.shape[1];k,v=caches(state,6,a.context,16);cos,sin=rope(1,offset,64)
        latent=model.flow_lm.bos_emb[None,None,:];noise=torch.randn(1,32)*(.3**.5)
        hidden=model.flow_lm.input_linear(latent).transpose(1,2).unsqueeze(2)
        inputs=dict(hidden=hidden,cos=cos,sin=sin,mask=mask(1,offset,a.context),keys=k,values=v,noise=noise[:,:,None,None])
        actual=lm(**inputs)
        condition=model.flow_lm.backbone(model.flow_lm.input_linear(latent),torch.empty(1,0,1024),latent,state)[:,-1]
        expected=noise+model.flow_lm.flow_net(condition,torch.zeros(1,1),torch.ones(1,1),noise)
        error=relative(actual[0].flatten(),expected.flatten());assert error<1e-5,error
        print('Decode FP32 relative RMS',error,flush=True)
        row=export('language',lm,inputs,['latent','eos','next_keys','next_values'],converter,'decode')
        for key,value in zip(['latent','eos','next_keys','next_values'],actual):
            path='decode-expected-'+key+'.f32';value.numpy().tofile(fixture/path);row['outputs'][key]=dict(path=path,shape=list(value.shape))
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/'language.aimodel')
        del program,converter;gc.collect()
    if a.stage in ['all','codec']:
        mimi_states=init_states(model.mimi,1,512)
        latent=torch.randn(1,32,1,1)*.2
        cos,sin=rope(16,0,64)
        inputs=dict(latent=latent,cos=cos,sin=sin,mask=mask(16,0,256,250),keys=torch.zeros(2,8,256,64),
            values=torch.zeros(2,8,256,64),state=torch.zeros(1,sum(r['count'] for r in codec.layout),1,1))
        actual=codec(**inputs)
        expected=model.mimi.decode_from_latent(latent[:,:,0].transpose(1,2)*model.flow_lm.emb_std+model.flow_lm.emb_mean,mimi_states)
        error=relative(actual[0].flatten(),expected.flatten());assert error<1e-5,error
        print('Codec FP32 relative RMS',error,flush=True)
        converter=TorchConverter();row=export('codec',codec,inputs,['pcm','next_keys','next_values','next_state'],converter)
        for key,value in zip(['pcm','next_keys','next_values','next_state'],actual):
            path='codec-expected-'+key+'.f32';value.numpy().tofile(fixture/path);row['outputs'][key]=dict(path=path,shape=list(value.shape))
        for batch in a.codec_batches:
            if batch==1:continue
            cos,sin=rope(16*batch,0,64)
            args=dict(latent=latent.half().repeat(1,1,1,batch),cos=cos,sin=sin,mask=mask(16*batch,0,256,250),
                      keys=inputs['keys'],values=inputs['values'],state=inputs['state'])
            export('codec',codec,args,['pcm','next_keys','next_values','next_state'],converter,'batch_'+str(batch))
        program=converter.to_coreai();program.optimize();program.save_asset(a.output/'codec.aimodel')
        del program,converter;gc.collect()
    voices={a.voice.stem:prefix}
    for path in a.extra_voices:
        extra=_import_model_state(path,torch.device('cpu'))
        voices[path.stem]=int(next(iter(extra.values()))['offset'][0])
    metadata=dict(schema_version=2,model_family='pocket',repository=REPOSITORY,revision=REVISION,source_revision=SOURCE_REVISION,
        tokenizer_revision=TOKENIZER_REVISION,voice_revision=VOICE_REVISION,precision=a.precision,sample_rate=24000,
        latent_dimension=32,hidden_size=1024,layers=6,heads=16,head_dimension=64,context_capacity=a.context,
        prefill_positions=a.prefill,codec_positions=16,codec_context_capacity=256,codec_attention_context=250,
        codec_layers=2,codec_heads=8,samples_per_latent=1920,temperature=.3,eos_threshold=-4.,
        sampler_decode_steps=1,minimum_frames_before_eos=6,maximum_tokens_per_chunk=50,attention_layout=a.attention_layout,
        gpu_language=a.gpu_language,codec_batches=a.codec_batches,normalization=a.normalization,
        codec_activation_precision=a.codec_activation_precision,
        tokens_per_second_estimate=3.,generation_seconds_padding=2.,voice_prefix_positions=voices,
        language=dict(english='en',french='fr',german='de',portuguese='pt',italian='it',spanish='es',dutch='nl')[a.language],preprocessing=preprocessing,model_recommended_frames_after_eos=config.model_recommended_frames_after_eos,
        voices=list(voices),codec_state_layout=codec.layout,compute_units=dict(language='gpu' if a.gpu_language else 'neural_engine',codec='neural_engine'))
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    ref_path=a.output/'reference.json'
    if a.stage!='all' and ref_path.exists():
        old=json.loads(ref_path.read_text());combined={(r['asset'],r['function']):r for r in old['stages']+rows}
        rows=list(combined.values())
    ref_path.write_text(json.dumps(dict(text=text,prepared_text=prepared,token_ids=ids[0].tolist(),stages=rows),indent=2)+'\n')
    shutil.copy2(Path(__file__).parent/'MODEL-LICENSE',a.output/'LICENSE')
    shutil.copy2(a.source/'LICENSE',a.output/'CODE-LICENSE')

if __name__=='__main__':main()
