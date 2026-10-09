"""Specialized Paradee graph stages; original recurrence and FFTs stay native."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, stages, write_cpu, REPOSITORY, REVISION, SOURCE_REVISION

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Kokoro'))
import ane


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--tokens',type=int,default=96)
    p.add_argument('--misaki',type=Path,required=True,help='Qualified Misaki frontend assets to include in the model')
    p.add_argument('--frames',type=int,default=192);p.add_argument('--fp32-normalization',action='store_true')
    p.add_argument('--precision',choices=['fp16','w8a16'],default='fp16')
    p.add_argument('--vocoder-precision',choices=['same','fp16','w8a16'],default='same')
    p.add_argument('--cpu-fp16-storage',action='store_true')
    p.add_argument('--vocoder-device',choices=['ane','gpu'],default='gpu')
    p.add_argument('--only-stage',choices=['text','prosody','acoustic','vocoder'])
    p.add_argument('--phonemes',default='həlˈO, ðɪs ɪz ɐ tˈɛst ʌv spˈiʧ sˈɪnθəsɪs ˌɔn ði ˈæpᵊl nˈʊɹᵊl ˈɛnʤən.')
    args=p.parse_args();torch.set_num_threads(2);args.output.mkdir(parents=True,exist_ok=True)
    if args.only_stage and (args.output/'metadata.json').exists():
        previous=json.loads((args.output/'metadata.json').read_text())
        if previous['token_capacity']!=args.tokens or previous['frame_capacity']!=args.frames:
            raise ValueError('--only-stage cannot change a bundle\'s capacities')
    vocabulary=json.loads((args.checkpoint/'config.json').read_text())['vocab']
    model=load(args.checkpoint,args.source);reference=stages(model,args.phonemes,vocabulary)
    t,n=reference['ids'].shape[-1],reference['asr'].shape[-1]
    print('Reference',t,'tokens',n,'frames',reference['waveform'].numel()/24000,'seconds',flush=True)
    assert t<=args.tokens and n<=args.frames,(t,n)
    pad=lambda value,count:F.pad(value,(0,count-value.shape[-1]))
    mask=lambda length,capacity:(torch.arange(capacity)<length).float().reshape(1,1,1,capacity)
    ane.FP32_NORMALIZATION=False
    decoder_source=SimpleNamespace(decoder=model.ds)
    modules=dict(text=ane.Text(model.ts,args.tokens).eval(),prosody=ane.Prosody(model.ts).eval(),acoustic=ane.Acoustic(decoder_source).eval())
    ane.FP32_NORMALIZATION=args.fp32_normalization
    modules['vocoder']=ane.Vocoder(decoder_source).eval()
    spectrum_capacity=(args.frames*120+32)//32*32
    ids=pad(reference['ids'],args.tokens)
    inputs=dict(text=dict(embeddings=model.ts.bert.embeddings.word_embeddings(ids),
                          text_embedding=model.ts.text_encoder.embedding(ids).transpose(1,2).unsqueeze(2),
                          valid=pad(torch.ones_like(reference['ids']).float(),args.tokens)),
                prosody=dict(shared=pad(reference['shared'].transpose(1,2).unsqueeze(2),args.frames),
                             style=model.ts.style,valid=mask(n,args.frames),valid2=mask(n*2,args.frames*2)),
                acoustic=dict(asr=pad(reference['asr'].unsqueeze(2),args.frames),f0=pad(reference['f0'][:,None,None],args.frames*2),
                              noise=pad(reference['noise'][:,None,None],args.frames*2),style=model.ds.style,
                              valid=mask(n,args.frames),valid2=mask(n*2,args.frames*2)),
                vocoder=dict(latent=pad(reference['latent'].unsqueeze(2),args.frames*2),
                             harmonics=pad(reference['harmonics'].unsqueeze(2),spectrum_capacity),style=model.ds.style,
                             valid20=mask(n*20,args.frames*20),valid120=mask(n*120+1,spectrum_capacity)))
    names=dict(text=['bert','text'],prosody=['f0','noise'],acoustic=['latent'],vocoder=['spectrum'])
    expected=dict(text=[reference['bert'][:,:,None],reference['cnn'][:,:,None]],
                  prosody=[reference['f0'][:,None,None],reference['noise'][:,None,None]],
                  acoustic=[reference['latent'][:,:,None]],vocoder=[reference['spectrum'][:,:,None]])
    fixture=args.output/'fixture';fixture.mkdir(exist_ok=True)
    for name,value in reference.items():
        value.detach().numpy().astype('int32' if name in ['ids','durations'] else 'float32').tofile(fixture/(name+('.i32' if name in ['ids','durations'] else '.f32')))
    report=dict(repository=REPOSITORY,revision=REVISION,source_revision=SOURCE_REVISION,phonemes=args.phonemes,
                tokens=t,frames=n,audio_seconds=reference['waveform'].numel()/24000,stages=[])
    for stage,module in modules.items():
        if args.only_stage and stage!=args.only_stage:continue
        actual=module(**inputs[stage]);actual=actual if isinstance(actual,tuple) else (actual,)
        errors=[float(torch.linalg.vector_norm(x[...,:y.shape[-1]]-y)/torch.linalg.vector_norm(y)) for x,y in zip(actual,expected[stage])]
        assert max(errors)<.0002,(stage,errors)
        print(stage,'authoring errors',errors,flush=True)
        module.half();values={k:v.detach().half() for k,v in inputs[stage].items()}
        stage_precision=args.precision if stage!='vocoder' or args.vocoder_precision=='same' else args.vocoder_precision
        if stage_precision=='w8a16':
            from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
            # Functional convs in the channel-first wrappers need a global
            # graph-mode rule; module-type-only rules miss those weights.
            config=QuantizerConfig(global_config=ModuleQuantizerConfig.presets.w8(axis=0))
            config.set_module_type(torch.nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
            config.set_module_type(torch.nn.Linear,ModuleQuantizerConfig.presets.w8(axis=0))
            quantizer=Quantizer(module,config)
            quantizer.prepare(tuple(values.values())).half()
            module=quantizer.finalize().half()
        for name,value in values.items():value.numpy().tofile(fixture/(stage+'-input-'+name+'.f16'))
        start=time.perf_counter()
        ep=torch.export.export(module,tuple(values.values())).run_decompositions(get_decomp_table())
        converter=TorchConverter().add_exported_program(ep,input_names=list(values),output_names=names[stage])
        program=converter.to_coreai();program.optimize();program.save_asset(args.output/(stage+'.aimodel'))
        report['stages'].append(dict(name=stage,precision=stage_precision,export_seconds=time.perf_counter()-start,relative_rms=errors,
                                     inputs={k:list(v.shape) for k,v in values.items()}))
        print('Saved',stage,flush=True);del ep,converter,program;gc.collect()
    write_cpu(model,args.output,half=args.cpu_fp16_storage)
    metadata=dict(schema_version=1,model_family='paradee',repository=REPOSITORY,revision=REVISION,
                  source_revision=SOURCE_REVISION,sample_rate=24000,token_capacity=args.tokens,frame_capacity=args.frames,
                  precision=args.precision,cpu_storage='float16' if args.cpu_fp16_storage else 'float32',
                  vocoder_precision=args.precision if args.vocoder_precision=='same' else args.vocoder_precision,
                  text_width=192,text_style_width=32,decoder_style_width=16,acoustic_channels=128,
                  phase_lock=dict(fft_size=1024,hop_size=256,smoothing_frames=33,lower_bin=86,upper_bin_exclusive=342,voiced_threshold=60),
                  vocabulary=vocabulary,model_names=list(modules),normalization='masked_full_utterance',
                  compute_units=dict(text='neural_engine',prosody='neural_engine',acoustic='neural_engine',vocoder='gpu' if args.vocoder_device=='gpu' else 'neural_engine'))
    spec = importlib.util.spec_from_file_location('misaki_package',Path(__file__).resolve().parents[1]/'Misaki/package.py')
    packaging = importlib.util.module_from_spec(spec); spec.loader.exec_module(packaging)
    metadata['frontend'] = packaging.attach(args.misaki,args.output)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.only_stage and (args.output/'reference.json').exists():
        previous=json.loads((args.output/'reference.json').read_text())
        if all(previous[k]==report[k] for k in ['phonemes','tokens','frames']):
            rows={row['name']:row for row in previous['stages']+report['stages']}
            report['stages']=[rows[name] for name in modules if name in rows]
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(args.checkpoint/'LICENSE',args.output/'LICENSE')


if __name__=='__main__':main()
