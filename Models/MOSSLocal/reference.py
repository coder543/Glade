"""Upstream FP32 fixtures; run on a larger host in an isolated environment."""
import argparse
import json
from pathlib import Path
import time

import torch
import numpy as np
import soundfile as sf
from safetensors.torch import save_file, load_file
from transformers import AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--codec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--codec-only',action='store_true')
    p.add_argument('--reference-audio',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a = p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if a.reference_audio:
        codes = None
    elif a.codec_only:
        codes = load_file(str(a.output/'codes.safetensors'))['codes']
        seconds = None
        text = 'Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.'
    else:
        model = AutoModel.from_pretrained(a.checkpoint,trust_remote_code=True,dtype=torch.float32,
                                         attn_implementation='eager').eval().to(a.device)
        Processor = get_class_from_dynamic_module('processing_moss_tts.MossTTSLocalProcessor',str(a.checkpoint))
        tokenizer = AutoTokenizer.from_pretrained(a.checkpoint,trust_remote_code=True)
        processor = Processor(tokenizer=tokenizer,audio_tokenizer=None,model_config=model.config)
        text = 'Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.'
        batch = processor([[processor.build_user_message(text=text,language='English')]],mode='generation')
        rows = batch['input_ids'].to(a.device)
        global_hidden = model.transformer(inputs_embeds=model._build_inputs_embeds(rows),use_cache=False).last_hidden_state
        local_input = global_hidden[:,-1:]
        local_hidden,past = model._decode_local_hidden_states_with_cache(local_input)
        data = dict(rows=rows.cpu().to(torch.int32),global_hidden=global_hidden.cpu(),local_input=local_input.cpu(),
                    local_hidden=local_hidden.cpu(),control=model.local_text_lm_head(local_hidden).cpu())
        code = torch.tensor([17],device=a.device)
        second_input = model.audio_embeddings[0](code).unsqueeze(1)
        second_hidden,_ = model._decode_local_hidden_states_with_cache(second_input,past_key_values=past)
        data.update(second_input=second_input.cpu(),second_hidden=second_hidden.cpu())
        save_file(data,str(a.output/'language.safetensors'))
        torch.manual_seed(42)
        if a.device == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        generated = model.generate(rows,max_new_frames=512,do_sample=True,audio_temperature=1.7,audio_top_p=0.8,audio_top_k=25)

        if a.device == 'cuda': torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        full = generated[0][1]
        codes = full[full[:,0].eq(model.config.audio_assistant_slot_token_id),1:].T.unsqueeze(1)
        save_file(dict(codes=codes.cpu().contiguous()),str(a.output/'codes.safetensors'))
        del model; torch.cuda.empty_cache()
    codec = AutoModel.from_pretrained(a.codec,trust_remote_code=True,dtype=torch.float32).eval().to(a.device)
    codec.set_attention_implementation('sdpa')
    codec.set_compute_dtype('fp32')
    codec.set_codec_weight_dtype('fp32')
    if a.reference_audio:
        wave, rate = sf.read(a.reference_audio,dtype='float32',always_2d=True)
        if rate != 48000 or wave.shape[1] not in (1,2):
            raise ValueError('Reference fixture must be 48 kHz mono or stereo')
        if wave.shape[1] == 1: wave = np.repeat(wave,2,axis=1)
        energy = np.mean(wave.astype(np.float64)**2)
        gain = 10**(np.clip(-20-10*np.log10(energy+1e-9),-3,3)/20)
        waveform = torch.from_numpy((wave*np.float32(gain)).T.copy()).unsqueeze(0).to(a.device)
        encoded = codec.encode(waveform,num_quantizers=12,chunk_duration=1.28)
        save_file(dict(waveform=waveform.cpu().contiguous(),codes=encoded.audio_codes.cpu().contiguous(),
                       encoder_hidden_states=encoded.encoder_hidden_states.cpu().contiguous()),str(a.output/'voice.safetensors'))
        (a.output/'result.json').write_text(json.dumps(dict(audio_seconds=len(wave)/rate,gain=float(gain),
            code_frames=encoded.audio_codes.shape[-1]),indent=2)+'\n')
        return
    audio = codec.decode(codes.to(a.device)).audio
    save_file(dict(waveform=audio.cpu().contiguous()),str(a.output/'codec.safetensors'))
    sf.write(str(a.output/'reference.wav'),audio[0].cpu().T.numpy(),48000)
    (a.output/'result.json').write_text(json.dumps(dict(text=text,frames=codes.shape[-1],generation_seconds=seconds),indent=2)+'\n')


if __name__ == '__main__': main()
