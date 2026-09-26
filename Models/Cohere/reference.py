"""Pinned, independent Transformers oracle for Cohere Transcribe."""
import json
from pathlib import Path
import torch
from transformers import CohereAsrForConditionalGeneration, AutoProcessor

REPOSITORY = 'CohereLabs/cohere-transcribe-03-2026'
REVISION = '76b8b23e8607f35f0265a23d481b338fb0e26aea'


def load(checkpoint, dtype=torch.float32):
    model = CohereAsrForConditionalGeneration.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation='sdpa', local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=False, local_files_only=True)
    return model, processor


def inputs(processor, pcm, language='en'):
    result = processor(audio=[pcm], language=language, sampling_rate=16000, return_tensors='pt')
    assert result['input_features'].shape[0] == 1, 'Reference fixture must fit one upstream chunk'
    return {key: result[key] for key in ('input_features', 'attention_mask', 'decoder_input_ids')}


@torch.inference_mode()
def main():
    import argparse, time, soundfile as sf
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    model, processor = load(a.checkpoint)
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    data = inputs(processor, pcm)
    data['input_features'].numpy().tofile(a.output/'features.f32')
    begin = time.perf_counter()
    enc = model.model.encoder(data['input_features'], attention_mask=data['attention_mask'])
    encoder_seconds = time.perf_counter()-begin
    enc.last_hidden_state.numpy().tofile(a.output/'encoder.f32')
    projected = model.model.decoder.proj(enc.last_hidden_state)
    projected.numpy().tofile(a.output/'projected.f32')
    begin = time.perf_counter()
    generated = model.generate(encoder_outputs=enc, attention_mask=data['attention_mask'],
        decoder_input_ids=data['decoder_input_ids'], max_new_tokens=1014, do_sample=False, num_beams=1)
    decoder_seconds = time.perf_counter()-begin
    ids = generated[0, data['decoder_input_ids'].shape[1]:].tolist()
    text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
    report = dict(repository=REPOSITORY, revision=REVISION, audio=str(a.audio), samples=len(pcm),
        feature_frames=data['input_features'].shape[1], valid_feature_frames=int(data['attention_mask'].sum()),
        encoder_frames=enc.last_hidden_state.shape[1], valid_encoder_frames=int(enc.attention_mask.sum()),
        encoder_seconds=encoder_seconds, decoder_seconds=decoder_seconds, prompt_ids=data['decoder_input_ids'][0].tolist(),
        text=text, token_ids=ids)
    (a.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)

if __name__ == '__main__': main()
