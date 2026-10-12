"""Original FP32 Nano language and waveform fixtures; no inference reimplementation."""
import argparse,json
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModel,AutoTokenizer
from safetensors.torch import save_file

REPOSITORY='OpenMOSS-Team/MOSS-TTS-Nano-100M'
REVISION='44502f80dbf9743528fa921cc544d662c685ebec'
CODEC_REPOSITORY='OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano'
CODEC_REVISION='6aa02b01e445cc585582cf0ba480bc3ea6c8dd68'
TEXT='Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.'

def load(path):
    config=AutoConfig.from_pretrained(str(path),trust_remote_code=True)
    config.attn_implementation='eager';config.local_transformer_attn_implementation='eager'
    model=AutoModel.from_pretrained(str(path),config=config,trust_remote_code=True,dtype=torch.float32).eval()
    return model,AutoTokenizer.from_pretrained(str(path),trust_remote_code=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','codec','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--text',default=TEXT)
    p.add_argument('--reference-audio',type=Path)
    p.add_argument('--voice-only',action='store_true')
    p.add_argument('--tokenizer-only',action='store_true')
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    if a.tokenizer_only:
        tokenizer=AutoTokenizer.from_pretrained(str(a.checkpoint),trust_remote_code=True)
        texts=[TEXT,'阳光穿过树叶，微风吹过空地。','木々の間から日差しが差し込みます。',
               'Une douce brise traverse la clairière.','Una brisa suave cruza el claro.',
               'Ein sanfter Wind weht durch die Lichtung.','İstanbul, ışık ve yağmur.',
               '나무 사이로 햇빛이 비칩니다.','تهب نسمة لطيفة بين الأشجار.',
               'NASA meets at 12:45 on October 9, 2026. The price is $1,234.50.',
               'Cafe\u0301 ＡＢＣ ①\u00a0test\u200b with\tspaces\n',
               '  abc   def  ','hello <s> world','<|im_start|>user\nhello<|im_end|>']
        (a.output/'tokenizer-fixture.json').write_text(json.dumps([
            dict(text=text,ids=tokenizer.encode(text,add_special_tokens=False)) for text in texts],ensure_ascii=False,indent=2)+'\n')
        return
    codec=AutoModel.from_pretrained(str(a.codec),trust_remote_code=True,dtype=torch.float32).eval()
    codec.config.compute_dtype='fp32'
    reference_codes=None
    if a.reference_audio:
        import soundfile as sf
        import torchaudio
        values,rate=sf.read(a.reference_audio,dtype='float32',always_2d=True)
        waveform=torch.from_numpy(values.T.copy())
        if rate!=48000:waveform=torchaudio.functional.resample(waveform,rate,48000)
        if waveform.shape[0]==1:waveform=waveform.repeat(2,1)
        assert waveform.shape[0]==2
        encoded=codec.encode(waveform[None],chunk_duration=1.28)
        reference_codes=encoded.audio_codes[:,0].T
        save_file({'waveform':waveform[None].contiguous(),'codes':encoded.audio_codes.to(torch.int32).contiguous(),
                   'encoder_hidden':encoded.encoder_hidden_states.contiguous()},str(a.output/'voice.safetensors'))
    if a.voice_only:
        assert reference_codes is not None
        return
    model,tokenizer=load(a.checkpoint)
    rows,mask=model.build_inference_input_ids(a.text,tokenizer,mode='voice_clone' if reference_codes is not None else 'continuation',prompt_audio_codes=reference_codes,device='cpu')
    embedded=model._build_inputs_embeds(rows)
    global_out=model.transformer(inputs_embeds=embedded,attention_mask=mask,use_cache=True,return_dict=True)
    last=global_out.last_hidden_state[:,-1:]
    local=model._decode_local_last_hidden_state(last)
    # Teacher forcing checks the cached local path at every native position.
    local_inputs=last
    local_hidden=[local]
    teacher_codes=torch.arange(16,dtype=torch.long)[None]+17
    for book in range(16):
        token=model.transformer.wte(torch.tensor([9])) if book==0 else model.audio_embeddings[book-1](teacher_codes[:,book-1])
        local_inputs=torch.cat([local_inputs,token[:,None]],1)
        local_hidden.append(model._decode_local_last_hidden_state(local_inputs))
    tensors={'rows':rows.to(torch.int32),'embedded':embedded,'global_hidden':global_out.last_hidden_state,
             'global_keys':torch.cat([k.permute(0,2,3,1).reshape(1,768,1,-1) for k,v in global_out.past_key_values],1),
             'global_values':torch.cat([v.permute(0,2,3,1).reshape(1,768,1,-1) for k,v in global_out.past_key_values],1),
             'local_inputs':local_inputs,'local_hidden':torch.stack(local_hidden,1),'teacher_codes':teacher_codes.to(torch.int32)}
    save_file({k:v.contiguous() for k,v in tensors.items()},str(a.output/'language.safetensors'))
    torch.manual_seed(42)
    codes=model.generate(rows,attention_mask=mask,max_new_frames=375,do_sample=True,
                         text_temperature=1.0,audio_temperature=.8,audio_top_p=.95,audio_top_k=25,audio_repetition_penalty=1.2).audio_token_ids
    assert codes.numel()>0
    save_file({'codes':codes.to(torch.int32).contiguous()},str(a.output/'codes.safetensors'))
    decoded=codec.decode(codes.permute(2,0,1),chunk_duration=1.28)
    wave=decoded.audio
    save_file({'waveform':wave.contiguous()},str(a.output/'waveform.safetensors'))
    (a.output/'fixture.json').write_text(json.dumps({'text':a.text,'frames':int(codes.shape[1]),'reference_conditioned':reference_codes is not None,'language_revision':REVISION,'codec_revision':CODEC_REVISION,'math':'float32','sampling':'official CLI defaults','seed':42},indent=2)+'\n')

if __name__=='__main__':main()
