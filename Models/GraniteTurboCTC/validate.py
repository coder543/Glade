"""Compare sequential ANE diagnostic tensors to quantized PyTorch authoring.

The normal benchmark must run without diagnostics. This explicitly expensive
validation is separate from timing, and does not infer accuracy from finiteness.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import GraniteSpeech5ForCTC, GraniteSpeech5FeatureExtractor
from tokenizers import Tokenizer

from ane import Stage, compress
from export import collapse


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--diagnostics', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--activation-reference', choices=['fp32', 'fp16'], default='fp32')
    args = p.parse_args()
    torch.set_num_threads(2)
    m = json.loads((args.bundle/'metadata.json').read_text())
    model = GraniteSpeech5ForCTC.from_pretrained(args.checkpoint, dtype=torch.float32, attn_implementation='eager').eval()
    pcm, sr = sf.read(args.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    features = GraniteSpeech5FeatureExtractor.from_pretrained(args.checkpoint)(pcm, sampling_rate=16000)['input_features']
    active = features.shape[1]
    capacity = next(s for s in m['frame_buckets'] if s >= active)
    hidden = torch.zeros(1, 320, 1, capacity, dtype=torch.float16)
    hidden[..., :active] = features.transpose(1, 2).unsqueeze(2).half()
    stages = []
    for index, (start, stop) in enumerate(zip(m['stage_boundaries'], m['stage_boundaries'][1:])):
        width, count = capacity//2**min(start, 2), active//2**min(start, 2)
        valid = torch.zeros(1, 1, 1, width, dtype=torch.float16)
        valid[..., :count] = 1
        inputs = dict(hidden=hidden, valid=valid)
        module = compress(Stage(model, start, stop, m['window_batch'], m.get('batched_heads', False),
            m.get('relative_attention', 'gather'), m.get('split_glu', False), m.get('partition_head', False)), inputs,
            'w8a16' if m['weight_precision'] == 'int8' else 'fp16', m['preserve_convolution_down'],
            m.get('preserve_ctc', False), m.get('preserve_relative', False))
        if args.activation_reference == 'fp32':
            # Isolate weight quantization from CPU FP16 kernel accumulation.
            # Source weights were already quantized/rounded by compress().
            module.float()
            inputs = {name: value.float() for name, value in inputs.items()}
        result = module(**inputs)
        if stop != 16:
            hidden = result
            ane = np.fromfile(args.diagnostics/f'stage_{index}-hidden.f16', dtype=np.float16).astype(np.float32).reshape(result.shape)
            ref = result.float().numpy()
            out_count = active//2**min(stop, 2)
            a, b = ane[..., :out_count], ref[..., :out_count]
            stats = dict(stage=index, finite=bool(np.isfinite(a).all()),
                relative_rms=float(np.linalg.norm(a-b)/np.linalg.norm(b)), max_error=float(np.max(np.abs(a-b))))
            print(stats, flush=True)
            stages.append(stats)
        else:
            scores, indices = [v.numpy() for v in result]
            def decode(scores, indices):
                winner = scores.argmax(1, keepdims=True)
                return (np.take_along_axis(indices, winner, 1) + winner*2048).flatten()[:active//4].astype(int).tolist()
            ref = decode(scores, indices)
            ane_s, ane_i = [np.fromfile(args.diagnostics/f'stage_{index}-{name}.f16', dtype=np.float16).reshape(scores.shape) for name in ['scores', 'indices']]
            actual = decode(ane_s, ane_i)
            tokens_ref, tokens_ane = collapse(ref), collapse(actual)
            tokenizer = Tokenizer.from_file(str(args.checkpoint/'tokenizer.json'))
            report = dict(activation_reference=args.activation_reference, stages=stages, frame_agreement=float(np.mean(np.array(ref)==actual)),
                quantized_reference_tokens=tokens_ref, ane_tokens=tokens_ane,
                quantized_reference_text=tokenizer.decode(tokens_ref), ane_text=tokenizer.decode(tokens_ane))
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print('Frame agreement', report['frame_agreement'], 'Reference:', report['quantized_reference_text'], 'ANE:', report['ane_text'], flush=True)


if __name__ == '__main__':
    main()
