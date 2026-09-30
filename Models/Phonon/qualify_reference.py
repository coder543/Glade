"""Compare the reused frontend, encoder and TDT search to stock Transformers."""
import argparse
import json
from pathlib import Path
import sys
import soundfile as sf
import torch
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Parakeet'))
from reference import load, features, encode, decode, vocabulary


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    model, state = load(a.checkpoint)
    processor = AutoProcessor.from_pretrained(a.checkpoint/'base', local_files_only=True)
    sp = vocabulary(a.checkpoint)
    rows = []
    for path in a.audio:
        pcm, rate = sf.read(path, dtype='float32')
        assert rate == 16000 and pcm.ndim == 1
        for count in sorted(set([min(len(pcm), 150013), len(pcm)])):
            samples = pcm[:count]
            mel, valid = features(samples, state)
            inputs = processor([samples], sampling_rate=16000, return_tensors='pt', padding=True)
            other = inputs.input_features
            assert other.shape == mel.shape
            assert torch.equal(valid, inputs.attention_mask.bool())
            mel_error = float((mel-other).abs().max())
            assert mel_error < 2e-4, mel_error
            ours = encode(model, mel, valid)
            expected = model.encoder_projector(model.encoder(input_features=mel, attention_mask=valid).last_hidden_state)
            expected = expected[:, :ours.shape[1]]
            error = float(torch.linalg.vector_norm(ours-expected)/torch.linalg.vector_norm(expected))
            assert error < 1e-5, error
            ids, times = decode(model, ours)
            native = model.generate(input_features=mel, attention_mask=valid,
                max_new_tokens=ours.shape[1]*model.config.max_symbols_per_step+1)
            native = getattr(native, 'sequences', native)[0].tolist()
            native = [int(i) for i in native if i != model.config.blank_token_id]
            assert ids == native, (ids, native)
            rows.append(dict(audio=path.name,samples=count,frontend_max_absolute=mel_error,
                encoder_relative_rms=error,token_ids=ids,token_frames=times,text=sp.decode(ids)))
            print(rows[-1], flush=True)
    a.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__': main()
