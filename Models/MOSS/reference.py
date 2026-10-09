"""Explicit upstream MOSS-TTS-v1.5 reference and disposable remote fixtures.

Run the unquantized checkpoint on the larger reference machine. The source of
truth remains OpenMOSS; no third-party TTS implementation generates fixtures.
"""
import argparse
import json
from pathlib import Path
import time

REPOSITORY = 'OpenMOSS-Team/MOSS-TTS-v1.5'
REVISION = 'cdd3b911b1585e3f2dbc7775ef10f9926f58850a'
CODEC_REPOSITORY = 'OpenMOSS-Team/MOSS-Audio-Tokenizer'
CODEC_REVISION = '3cd226ba2947efa357ef453bcad111b6eafba782'
TEXT = 'Hello, this is a test of speech synthesis on Apple Silicon.'


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel, AutoProcessor
    from safetensors.torch import save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--text', default=TEXT)
    p.add_argument('--max-tokens', type=int, default=512)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('Loading original processor and FP32 audio tokenizer', flush=True)
    processor = AutoProcessor.from_pretrained(str(args.checkpoint),
        codec_path=str(args.codec), trust_remote_code=True)
    processor.audio_tokenizer.to('cuda').eval()
    print('Loading original BF16 language checkpoint', flush=True)
    model = AutoModel.from_pretrained(str(args.checkpoint), trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    batch = processor([[processor.build_user_message(text=args.text, language='English')]],
                      mode='generation')
    ids = batch['input_ids'].to('cuda')
    mask = batch['attention_mask'].to('cuda')
    np.save(args.output/'prompt-ids.npy', ids.cpu().numpy())
    np.save(args.output/'prompt-mask.npy', mask.cpu().numpy())

    with torch.inference_mode():
        print('Saving unquantized prompt and layer-0 numerical fixtures', flush=True)
        embeddings = model.get_input_embeddings(ids)
        # A small layer-0 checkpoint avoids loading the whole 17 GB backbone
        # during authoring on the 16 GB Mac.
        save_file({k:v.detach().cpu().contiguous() for k,v in
                   model.language_model.layers[0].state_dict().items()},
                  str(args.output/'language-layer-0.safetensors'))
        result = model.language_model(inputs_embeds=embeddings,
            attention_mask=mask, use_cache=False, output_hidden_states=True)
        save_file({'embeddings':embeddings.float().cpu().contiguous(),
                   'layer0_output':result.hidden_states[1].float().cpu().contiguous(),
                   'final_hidden':result.last_hidden_state.float().cpu().contiguous()},
                  str(args.output/'prompt-reference.safetensors'))
        del result, embeddings
        torch.cuda.synchronize()
        print('Generating original delayed audio codebooks', flush=True)
        start = time.perf_counter()
        generated = model.generate(input_ids=ids, attention_mask=mask,
                                   max_new_tokens=args.max_tokens)
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter()-start
        prefix, sequence = generated[0]
        np.save(args.output/'assistant-ids.npy', sequence.cpu().numpy())
        np.save(args.output/'assistant-prefix-length.npy', np.array(int(prefix)))
        de_delayed = processor.apply_de_delay_pattern(sequence[:,1:])
        valid = (de_delayed != model.config.audio_pad_code).any(dim=1)
        codes = de_delayed[valid]
        np.save(args.output/'audio-codes.npy', codes.cpu().numpy())
        print('Decoding original waveform', flush=True)
        start = time.perf_counter()
        decoded = processor.decode(generated)
        torch.cuda.synchronize()
        codec_seconds = time.perf_counter()-start
        waveform = decoded[0].audio_codes_list[0].numpy()
        sf.write(args.output/'reference.wav', waveform, 24000, subtype='FLOAT')
        report = dict(repository=REPOSITORY, revision=REVISION,
            codec_repository=CODEC_REPOSITORY, codec_revision=CODEC_REVISION,
            text=args.text, language='English', seed=42,
            language_precision='original BF16', codec_precision='original FP32',
            torch=torch.__version__, transformers=__import__('transformers').__version__,
            hardware=torch.cuda.get_device_name(), prompt_positions=ids.shape[1],
            assistant_positions=sequence.shape[0], prefix_positions=int(prefix),
            code_frames=codes.shape[0], audio_seconds=len(waveform)/24000,
            generation_seconds=generation_seconds, codec_seconds=codec_seconds,
            rtfx=(len(waveform)/24000)/(generation_seconds+codec_seconds),
            max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            sampling=dict(text_temperature=1.5,text_top_p=1.,text_top_k=50,
                          audio_temperature=1.7,audio_top_p=.8,audio_top_k=25))
        (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
