"""Author source-validated Qwen3-ASR audio, prefill and cached decoder assets."""
import argparse, gc, json, shutil, time
from pathlib import Path
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, relative_rms, REPOSITORY, REVISION
from graphs import Subsampling, AudioEncoder, Prefill, Decode, ChunkedPrefill, PaddedBatchDecode, VocabularyHead, compress, compress_shared_text


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','fixture','output']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--precision',choices=['fp16','w8a16'],default='w8a16')
    p.add_argument('--layers-per-stage',type=int,default=7)
    p.add_argument('--prefill',type=int,default=512)
    p.add_argument('--maximum-audio-seconds',type=float,default=30)
    p.add_argument('--context',type=int,default=1024)
    p.add_argument('--context-buckets',type=int,nargs='+')
    p.add_argument('--compact-cache',action='store_true')
    p.add_argument('--batches',type=int,nargs='+',default=[1,8])
    p.add_argument('--stage',default='all')
    p.add_argument('--split-cache-attention',action='store_true')
    p.add_argument('--batch-decoder-qk-norm',action='store_true')
    p.add_argument('--gpu-decoder',action='store_true',help='Experimental Linear/SDPA decoder; ANE prefill remains unchanged')
    p.add_argument('--decoder-only',action='store_true',help='Export separate decoder assets; reuse separately qualified prefill assets')
    p.add_argument('--text-block-size',type=int,choices=[32,64,128],help='Experimental single-lane shared prefill/decode block graph')
    a=p.parse_args(); torch.set_num_threads(2)
    assert 28%a.layers_per_stage==0 and a.batches==sorted(set(a.batches))
    assert all(b in [1,2,4,5,8,16,32] for b in a.batches)
    assert 128<=a.prefill<a.context<=65536 and a.prefill%128==0 and a.context%128==0
    assert 0 < a.maximum_audio_seconds <= 1200
    assert int(np.ceil(a.maximum_audio_seconds))*13+32 <= a.prefill, 'audio and prompt must fit prefill'
    contexts=a.context_buckets or [a.context]
    assert contexts==sorted(set(contexts)) and contexts[-1]==a.context
    assert all(a.prefill<=n<=a.context and n%128==0 for n in contexts)
    assert len(contexts)==1 or a.compact_cache
    if a.text_block_size:
        assert a.batches[0]==1 and max(a.batches)<=a.text_block_size and a.compact_cache and not a.decoder_only and not a.gpu_decoder
    a.output.mkdir(parents=True,exist_ok=True)
    fixture=json.loads((a.fixture/'fixture.json').read_text())
    assert fixture['dtype']=='fp32', 'authoring qualification requires FP32 source outputs'
    model,processor=load(a.checkpoint,a.processor,dtype=torch.bfloat16,
        text_only=a.stage=='text' or a.stage.startswith('text_') or a.stage=='head',
        text_layer_range=(int(a.stage[5:])*a.layers_per_stage,(int(a.stage[5:])+1)*a.layers_per_stage)
            if a.stage.startswith('text_') else None)
    def tensor(name):
        spec=fixture['tensors'][name]
        return torch.from_numpy(np.fromfile(a.fixture/spec['path'],np.float32).reshape(spec['shape']))
    report=[]
    def entry(converter,module,inputs,name,outputs):
        start=time.perf_counter()
        ep=torch.export.export(module,tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep,entrypoint_name=name,input_names=list(inputs),output_names=outputs)
        print('Authored',name,time.perf_counter()-start,flush=True)
    def save_asset(name,converter):
        program=converter.to_coreai(); program.optimize(); program.save_asset(a.output/(name+'.aimodel'))
        print('Saved',name,flush=True)
    def save_probe(name,inputs,expected,function='main',active_positions=None):
        root=a.output/'diagnostics'; root.mkdir(exist_ok=True)
        probe=dict(asset=str((a.output/(name+'.aimodel')).resolve()),function=function,
            expected=name+'-expected.f32',output_name='hidden',output_shape=list(expected.shape),
            active_positions=active_positions or expected.shape[-1],inputs={})
        expected.float().numpy().tofile(root/probe['expected'])
        for k,v in inputs.items():
            file=name+'-'+k+'.f16'; v.half().numpy().tofile(root/file)
            probe['inputs'][k]=dict(path=file,shape=list(v.shape))
        (root/(name+'.json')).write_text(json.dumps(probe,indent=2)+'\n')
    boundaries=list(range(0,29,a.layers_per_stage))
    metadata=dict(format='qwen3-asr-coreai-v1',repository=REPOSITORY,revision=REVISION,
        precision=a.precision,sample_rate=16000,maximum_audio_seconds=a.maximum_audio_seconds,
        mel_bins=128,fft_size=400,hop_samples=160,mel_chunk_frames=100,cnn_batch=8,
        cnn_positions_per_chunk=13,audio_window_positions=104,audio_capacity=128,
        hidden_size=2048,audio_hidden_size=1024,vocabulary_size=151936,
        text_stage_boundaries=boundaries,prefill_capacity=a.prefill,context_capacity=a.context,
        decoder_batches=a.batches,key_value_channels_per_layer=1024,head_dimension=128,
        rope_theta=1000000,eos_token_ids=list(model.config.eos_token_id),
        audio_token_id=model.config.audio_token_id,asr_text_token_id=processor.tokenizer.convert_tokens_to_ids('<asr_text>'),
        head_partition_size=2048,head_partitions=75,
        decoder_cache_layout='layer_channels_lane_time',minimum_audio_samples=8000)
    metadata.update(split_cache_attention=a.split_cache_attention or a.text_block_size is not None,
                    batch_decoder_qk_norm=a.batch_decoder_qk_norm or a.text_block_size is not None)
    metadata.update(decoder_context_buckets=contexts,compact_cache=a.compact_cache)
    metadata['gpu_sdpa_decoder']=a.gpu_decoder
    if a.decoder_only: metadata['text_decoder_assets']=[f'decoder_{i}' for i in range(len(boundaries)-1)]
    if a.text_block_size: metadata['text_block_size']=a.text_block_size
    if a.stage in ['all','resources']:
        (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        processor.feature_extractor.mel_filters.T.astype('float32').tofile(a.output/'mel-filter.f32')
        torch.hann_window(400).numpy().tofile(a.output/'window.f32')
        model.get_input_embeddings().weight.detach().half().numpy().tofile(a.output/'embeddings.f16')
        shutil.copy2(a.processor/'tokenizer.json',a.output/'tokenizer.json')
        tokenizer=processor.tokenizer
        # Client language names follow the upstream processor, rather than model code.
        from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME
        prefix=tokenizer.encode('<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>',add_special_tokens=False)
        suffix=tokenizer.encode('<|audio_end|><|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False)
        prompts=dict(prefix=prefix,suffix=suffix,languages={code:tokenizer.encode('language '+name+'<asr_text>',add_special_tokens=False)
            for code,name in LANGUAGE_CODE_TO_NAME.items()})
        (a.output/'prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')
        expected_ids=prefix+[metadata['audio_token_id']]*len(tensor('audio_output'))+suffix
        assert fixture['input_ids']==expected_ids or any(fixture['input_ids']==expected_ids+hint for hint in prompts['languages'].values()), 'prompt convention mismatch'
    # Text-only experiments do not need a resident audio tower or embedding
    # table. Release those references before allocating FP32 authoring stages.
    if a.stage == 'text' or a.stage.startswith('text_') or a.stage == 'head':
        model.model.audio_tower=None
        model.model.multi_modal_projector=None
        model.model.language_model.embed_tokens=None
        if a.stage != 'head': model.lm_head=None
        else: model.model.language_model.layers=torch.nn.ModuleList()
        gc.collect()
    if a.stage in ['all','subsampling']:
        module=Subsampling(model.model.audio_tower).float().eval()
        mel=tensor('features')[0,:,:800].reshape(128,8,100).permute(1,0,2).unsqueeze(1).contiguous()
        expected=tensor('audio_input')[:104].T[None,:,None,:]
        inputs=dict(mel=mel)
        actual=module(**inputs); error=relative_rms(actual,expected); assert error<1e-4,error
        report.append(dict(stage='subsampling',relative_rms=error))
        module=compress(module,inputs,a.precision); inputs={k:v.half() for k,v in inputs.items()}
        converter=TorchConverter(); entry(converter,module,inputs,'main',['hidden']); save_asset('subsampling',converter)
        save_probe('subsampling',inputs,expected)
        del module,converter; gc.collect()
    if a.stage in ['all','audio']:
        module=AudioEncoder(model.model.audio_tower,model.model.multi_modal_projector).float().eval()
        active=min(104,len(tensor('audio_input')))
        inputs=dict(hidden=torch.nn.functional.pad(tensor('audio_input')[:active].T[None,:,None,:],(0,128-active)),
                    valid=(torch.arange(128)<active).float()[None,None,None,:])
        expected=tensor('audio_output')[:active].T[None,:,None,:]
        error=relative_rms(module(**inputs)[...,:active],expected); assert error<1e-4,error
        report.append(dict(stage='audio',relative_rms=error))
        module=compress(module,inputs,a.precision); inputs={k:v.half() for k,v in inputs.items()}
        converter=TorchConverter(); entry(converter,module,inputs,'main',['hidden']); save_asset('audio',converter)
        save_probe('audio',inputs,torch.nn.functional.pad(expected,(0,128-active)))
        del module,converter; gc.collect()
    active=len(fixture['input_ids']); assert active<=a.prefill
    cos,sin=model.model.language_model.rotary_emb(torch.zeros(1,1,a.prefill,128),torch.arange(a.prefill)[None,:])
    cos,sin=[x.transpose(1,2).unsqueeze(2).float() for x in (cos,sin)]
    mask=torch.where(torch.arange(a.prefill)[:,None]<=torch.arange(a.prefill)[None,:],0.,-40000.)[None,:,None,:]
    for stage,first in enumerate(boundaries[:-1]):
        name='text_'+str(stage)
        if a.stage not in ['all','text',name]: continue
        module=Prefill(model.model.language_model.layers[first:boundaries[stage+1]]).float().eval()
        for layer in module.layers: layer.batch_qk_norm=True
        hidden=torch.nn.functional.pad(tensor('text_'+str(first)).transpose(1,2).unsqueeze(2),(0,a.prefill-active))
        inputs=dict(hidden=hidden,cos=cos,sin=sin,mask=mask)
        expected=tensor('text_'+str(boundaries[stage+1])).transpose(1,2).unsqueeze(2)
        # Check source semantics on the fixture's active prefix. Padding is
        # causal and cannot affect those positions; avoid allocating quadratic
        # FP32 attention over thousands of unused authoring-fixture positions.
        validation=dict(hidden=hidden[...,:active],cos=cos[...,:active],sin=sin[...,:active],
                        mask=mask[:, :active, :, :active])
        actual,keys,values=module(**validation)
        error=relative_rms(actual[...,:active],expected); assert error<1e-4,error
        for local,index in enumerate(range(first,boundaries[stage+1])):
            expected_k=tensor('key_'+str(index)).transpose(2,3).reshape(1,1024,1,active)
            expected_v=tensor('value_'+str(index)).transpose(2,3).reshape(1,1024,1,active)
            assert relative_rms(keys[:,local*1024:(local+1)*1024,:,:active],expected_k)<1e-4
            assert relative_rms(values[:,local*1024:(local+1)*1024,:,:active],expected_v)<1e-4
        report.append(dict(stage=name,relative_rms=error,kv_parity=True))
        converter=TorchConverter()
        if a.text_block_size:
            # One graph serves causal prompt blocks and the first position of
            # single-token decode blocks. Future block positions cannot affect
            # earlier ones, so the same loaded weights serve both phases.
            block=a.text_block_size
            module=ChunkedPrefill(module.layers,block)
            compressed=False
            for context in contexts:
                block_mask=torch.full((1,context+block,1,block),-40000.)
                block_mask[:,context:]=mask[:,:block,:,:block]
                arguments=dict(hidden=hidden[...,:block].half(),cos=cos[...,:block].half(),sin=sin[...,:block].half(),
                    mask=block_mask.half(),keys=torch.zeros(1,1024*a.layers_per_stage,1,context,dtype=torch.float16),
                    values=torch.zeros(1,1024*a.layers_per_stage,1,context,dtype=torch.float16))
                if not compressed:
                    module=compress_shared_text(module,{k:v.float() for k,v in arguments.items()},a.precision); compressed=True
                entry(converter,module,arguments,f'context_{context}',['hidden','keys','values'])
            for batch in a.batches:
                if batch==1: continue
                decoder=PaddedBatchDecode(module.layers,batch,block)
                for context in contexts:
                    arguments=dict(hidden=torch.zeros(1,2048,1,block,dtype=torch.float16),
                        cos=torch.ones(1,128,1,block,dtype=torch.float16),sin=torch.zeros(1,128,1,block,dtype=torch.float16),
                        mask=torch.zeros(1,context+1,batch,1,dtype=torch.float16),
                        keys=torch.zeros(1,1024*a.layers_per_stage,batch,context,dtype=torch.float16),
                        values=torch.zeros(1,1024*a.layers_per_stage,batch,context,dtype=torch.float16))
                    decode_name='decode_'+str(batch)+(('_context_'+str(context)) if context!=a.context else '')
                    entry(converter,decoder,arguments,decode_name,['hidden','keys','values'])
                del decoder
            save_asset(name,converter)
            del module,converter,actual,keys,values
            gc.collect()
            continue
        if not a.decoder_only:
            module=compress(module,validation,a.precision); inputs={k:v.half() for k,v in inputs.items()}
            entry(converter,module,inputs,'prefill',['hidden','keys','values'])
            save_probe(name,inputs,torch.nn.functional.pad(expected,(0,a.prefill-active)),function='prefill',active_positions=active)
        # Build decode after prefill is serialized, rather than keeping two
        # complete FP32 copies alive throughout quantization/export.
        del module,actual,keys,values
        gc.collect()
        if a.gpu_decoder:
            from gpu import Decode as GPUDecode, compress as gpu_compress
            decoder=GPUDecode(model.model.language_model.layers[first:boundaries[stage+1]]).float().eval()
        else:
            decoder=Decode(Prefill(model.model.language_model.layers[first:boundaries[stage+1]]).float().eval().layers,
                split_cache_attention=a.split_cache_attention)
            for layer in decoder.layers: layer.batch_qk_norm=a.batch_decoder_qk_norm
        compressed=False
        for batch in a.batches:
            for context in contexts:
                arguments=dict(hidden=torch.zeros(1,2048,1,batch,dtype=torch.float16),cos=torch.ones(1,128,1,batch,dtype=torch.float16),
                    sin=torch.zeros(1,128,1,batch,dtype=torch.float16),mask=torch.zeros(1,context+1,batch,1,dtype=torch.float16),
                    keys=torch.zeros(1,1024*a.layers_per_stage,batch,context,dtype=torch.float16),
                    values=torch.zeros(1,1024*a.layers_per_stage,batch,context,dtype=torch.float16))
                if not compressed:
                    decoder=(gpu_compress if a.gpu_decoder else compress)(decoder,{k:v.float() for k,v in arguments.items()},a.precision); compressed=True
                decode_name='decode_'+str(batch)+(('_context_'+str(context)) if context!=a.context else '')
                entry(converter,decoder,arguments,decode_name,['hidden','keys','values'])
        save_asset(f'decoder_{stage}' if a.decoder_only else name,converter)
        del decoder,converter; gc.collect()
    if a.stage in ['all','head']:
        if a.gpu_decoder:
            from gpu import VocabularyHead as GPUHead, compress as gpu_compress
            module=GPUHead(model.model.language_model.norm,model.lm_head).float().eval()
        else: module=VocabularyHead(model.model.language_model.norm,model.lm_head).float().eval()
        inputs=dict(hidden=tensor('text_28')[:,-1:].transpose(1,2).unsqueeze(2))
        actual=module(**inputs).flatten(); partitions=75
        token=int(actual[:partitions].argmax())*2048+int(actual[partitions+actual[:partitions].argmax()])
        assert token==int(tensor('first_logits').argmax()), (token,int(tensor('first_logits').argmax()))
        report.append(dict(stage='head',source_token_parity=True,token=token))
        module=(gpu_compress if a.gpu_decoder else compress)(module,inputs,a.precision); converter=TorchConverter()
        for batch in a.batches: entry(converter,module,dict(hidden=torch.zeros(1,2048,1,batch).half()),'batch_'+str(batch),['decisions'])
        save_asset('head',converter)
    (a.output/('authoring-'+a.stage+'.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
