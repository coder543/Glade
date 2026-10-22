"""Export and numerically verify specialized TurboCTC stages.

Use a Core AI Python environment plus transformers 5.16.1. All generated
weights and fixtures live outside Git. This is an explicit real-model operation.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from transformers import GraniteSpeech5ForCTC, GraniteSpeech5FeatureExtractor
from tokenizers import Tokenizer

from ane import Stage, compress

REPOSITORY = "ibm-granite/granite-speech-5.0-470m-turboctc"
REVISION = "1dd23f46f6d4e6eae2531982ba2e33220086dd97"
LANGUAGES = ["en", "fr", "de", "es", "pt", "it", "ja"]


def collapse(ids):
    return [int(v) for i, v in enumerate(ids) if v and (i == 0 or v != ids[i-1])]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[3072],
                   help='Static capacities; the single-shape default is qualified on iPhone and Mac')
    p.add_argument('--boundaries', type=int, nargs='+', default=[0, 16])
    p.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    p.add_argument('--window-batch', type=int, default=4)
    p.add_argument('--relative-attention', choices=['gather', 'fourier'], default='fourier')
    p.add_argument('--preserve-relative', action='store_true', help='Matched FP16 relative-table control; automatic for Fourier constants')
    p.add_argument('--batched-heads', action='store_true', help='Diagnostic layout; currently fails ANE compilation on M3')
    p.add_argument('--preserve-conv-down', action=argparse.BooleanOptionalAction, default=True,
                   help='Keep convolution output weights in FP16; disabling failed numerical validation')
    p.add_argument('--preserve-ctc', action='store_true', help='Diagnostic FP16 CTC projections; no measured accuracy benefit')
    p.add_argument('--only-stage', type=int)
    p.add_argument('--split-glu', action=argparse.BooleanOptionalAction, default=False,
                   help='Opt-in compiler workaround; no demonstrated single-shape inference benefit')
    p.add_argument('--partition-head', action=argparse.BooleanOptionalAction, default=False,
                   help='Opt-in separate vocabulary projections; duplicates weights shared with self-conditioning')
    args = p.parse_args()
    assert args.window_batch > 0
    args.preserve_relative |= args.relative_attention == 'fourier'
    assert args.frames == sorted(set(args.frames)) and all(s > 0 and s % 512 == 0 for s in args.frames)
    assert args.boundaries == sorted(set(args.boundaries)) and args.boundaries[0] == 0 and args.boundaries[-1] == 16
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer_spec = json.loads((args.checkpoint/'tokenizer.json').read_text())
    assert tokenizer_spec['model']['byte_fallback']
    assert tokenizer_spec['model']['vocab']['<unk>'] == 0
    assert [step['type'] for step in tokenizer_spec['decoder']['decoders']] == ['Replace', 'ByteFallback', 'Fuse', 'Strip']
    torch.set_num_threads(2)
    model = GraniteSpeech5ForCTC.from_pretrained(args.checkpoint, dtype=torch.float32, attn_implementation='eager').eval()
    extractor = GraniteSpeech5FeatureExtractor.from_pretrained(args.checkpoint)
    pcm, sr = sf.read(args.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    # A bounded fixture used for parity at every exported capacity.
    pcm = pcm[:min(len(pcm), args.frames[0] * 320 - 321)]
    features = extractor(pcm, sampling_rate=16000)['input_features']
    active = features.shape[1]
    features.numpy().tofile(args.output/'reference-features.f32')
    hidden = model.encoder.input_linear(features)
    valid = torch.ones(1, active, dtype=torch.bool)
    states = {0: features}
    lengths = {0: active}
    for i, layer in enumerate(model.encoder.layers):
        hidden = layer(hidden, attention_mask=valid, position_embeddings=model.encoder.attention_dists)
        if i < 2:
            valid = valid[:, :valid.shape[1]//2*2].reshape(1, -1, 2).all(-1)
        if i == 7:
            hidden = hidden + model.encoder.out_mid(model.encoder.out(hidden).softmax(-1))
        if i+1 in args.boundaries:
            states[i+1], lengths[i+1] = hidden.clone(), hidden.shape[1]
    logits = model.ctc_head(hidden)
    ids = collapse(logits.argmax(-1)[0].tolist())
    tokenizer = Tokenizer.from_file(str(args.checkpoint/'tokenizer.json'))
    metadata = dict(format='granite-turboctc-coreai-v1', repository=REPOSITORY, revision=REVISION,
        languages=LANGUAGES, text_decoder='sentencepiece-bytefallback',
        frame_buckets=args.frames, stage_boundaries=args.boundaries, input_channels=320, hidden_channels=1024,
        vocabulary_size=16384, blank_id=0, vocabulary_partition=2048, attention_window=128,
        weight_precision='int8' if args.precision == 'w8a16' else 'fp16', activation_precision='fp16',
        preserve_convolution_down=args.preserve_conv_down, preserve_ctc=args.preserve_ctc,
        batched_heads=args.batched_heads, window_batch=args.window_batch)
    metadata.update(relative_attention=args.relative_attention, preserve_relative=args.preserve_relative,
        split_glu=args.split_glu, partition_head=args.partition_head)
    meta_path = args.output/'metadata.json'
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        for flag in ['preserve_ctc', 'batched_heads', 'preserve_relative', 'split_glu', 'partition_head']:
            existing.setdefault(flag, False)
        existing.setdefault('relative_attention', 'gather')
        assert existing == metadata, 'Refuse to mix different export configurations'
    meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    shutil.copy2(args.checkpoint/'tokenizer.json', args.output/'tokenizer.json')
    report = dict(fixture_samples=len(pcm), input_frames=active,
        parameter_count=sum(p.numel() for p in model.parameters()),
        reference_transformers_version=__import__('transformers').__version__,
        token_ids=ids, text=tokenizer.decode(ids), stages=[])
    print('Reference', report['text'], flush=True)
    for stage_index, (start, stop) in enumerate(zip(args.boundaries, args.boundaries[1:])):
        if args.only_stage is not None and args.only_stage != stage_index:
            continue
        asset = args.output/f'stage_{stage_index}.aimodel'
        if asset.exists():
            print('Reusing', asset, flush=True)
            continue
        converter = TorchConverter()
        for capacity in args.frames:
            width = capacity // 2**min(start, 2)
            count = lengths[start]
            channels = 320 if start == 0 else 1024
            x = torch.zeros(1, channels, 1, width)
            x[..., :count] = states[start].transpose(1, 2).unsqueeze(2)
            mask = torch.zeros(1, 1, 1, width)
            mask[..., :count] = 1
            inputs = dict(hidden=x, valid=mask)
            module = Stage(model, start, stop, args.window_batch, args.batched_heads, args.relative_attention,
                args.split_glu, args.partition_head).eval()
            actual = module(**inputs)
            if stop == 16:
                scores, indices = actual
                winner = scores[:, :, :, :lengths[stop]].argmax(1, keepdim=True)
                tokens = (indices[:, :, :, :lengths[stop]].gather(1, winner) + winner*2048).flatten().int().tolist()
                assert tokens == logits.argmax(-1).flatten().tolist(), 'Float32 final token parity failed'
                relative = 0.0
            else:
                expected = states[stop].transpose(1, 2).unsqueeze(2)
                relative = float(torch.linalg.vector_norm(actual[..., :lengths[stop]] - expected) / torch.linalg.vector_norm(expected))
                assert relative < 1e-4, (stage_index, relative)
            if capacity == args.frames[0]:
                fixture = dict(stage=stage_index, capacity=capacity, inputs={}, output_frames=lengths[stop])
                for name, value in inputs.items():
                    path = f'stage-{stage_index}-{name}.f16'
                    value.numpy().astype(np.float16).tofile(args.output/path)
                    fixture['inputs'][name] = dict(path=path, shape=list(value.shape))
                outputs = actual if isinstance(actual, tuple) else (actual,)
                fixture['outputs'] = []
                for i, value in enumerate(outputs):
                    path = f'stage-{stage_index}-output-{i}.f32'
                    value.numpy().tofile(args.output/path)
                    fixture['outputs'].append(dict(path=path, shape=list(value.shape)))
                (args.output/f'fixture-{stage_index}.json').write_text(json.dumps(fixture, indent=2)+'\n')
            inputs = {name: value.half() for name, value in inputs.items()}
            module = compress(module, inputs, args.precision, args.preserve_conv_down, args.preserve_ctc, args.preserve_relative)
            begin = time.perf_counter()
            ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep, entrypoint_name=f'frames_{capacity}', input_names=list(inputs),
                output_names=['scores', 'indices'] if stop == 16 else ['hidden'])
            report['stages'].append(dict(stage=stage_index, capacity=capacity, authoring_relative_rms=relative))
            print('Authored', stage_index, capacity, 'RMS', relative, 'seconds', time.perf_counter()-begin, flush=True)
            del module, ep, inputs, actual
            gc.collect()
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(asset)
        print('Saved', asset, flush=True)
        del converter, program
        gc.collect()
    (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
