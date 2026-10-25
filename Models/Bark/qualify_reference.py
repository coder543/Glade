"""Check the independent frontend/greedy reference against stock HF generation."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS/'Parakeet'))
sys.path.insert(0, str(MODELS))
from reference import load, features, encode, decode, vocabulary, identity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, frontend = load(args.checkpoint)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    pcm, rate = sf.read(args.audio, dtype='float32')
    if rate != 16000 or pcm.ndim != 1:
        parser.error('audio must be mono 16 kHz')
    padded = np.concatenate([np.zeros(4000, np.float32), pcm])
    inputs = processor(padded, sampling_rate=16000, return_tensors='pt')
    mel, mask = features(padded, frontend)
    feature_error = float((inputs.input_features - mel).abs().max())
    assert torch.equal(inputs.attention_mask.bool(), mask)
    assert feature_error < .0005, feature_error
    native = model.generate(**inputs).sequences[0].tolist()
    # Stock generation includes its initial decoder-start blank and blank steps.
    tokens = [token for token in native if token != model.config.blank_token_id]
    encoded = encode(model, mel, mask)
    ids, times = decode(model, encoded)
    text = processor.decode(native, skip_special_tokens=True)
    rewritten = vocabulary(args.checkpoint).decode(ids)
    if tokens != ids or text != rewritten:
        raise ValueError(f'Greedy reference differs from stock generation: {text!r} / {rewritten!r}')
    args.output.write_text(json.dumps(dict(repository=identity(model)[0], revision=identity(model)[1],
        audio=str(args.audio), sample_count=len(pcm), leading_silence_samples=4000,
        feature_max_absolute_error=feature_error, token_ids=ids, token_frames=times,
        text=text, stock_generation_token_parity=True,
        parameter_count=sum(p.numel() for p in model.parameters())), indent=2)+'\n')
    print('Stock generation parity:', text, flush=True)


if __name__ == '__main__':
    main()
