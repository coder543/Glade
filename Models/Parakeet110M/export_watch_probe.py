"""Diagnostic Core ML encoder export for watchOS Core AI compiler failures.

This is not a shipping bundle. It preserves the full-attention 192-frame graph,
exports real-audio input/output fixtures, and leaves the qualified Core AI assets
untouched. The Core ML compressor is qualified independently from Core AI W8.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coremltools as ct
import coremltools.optimize.coreml as optimization
import numpy as np
import soundfile as sf
import torch

from Parakeet110M.reference import load, features, encode, ctc, vocabulary, REPOSITORY, REVISION
from Parakeet110M.ane import Encoder, Subsampling
from Parakeet.activation import replace_silu


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['encoder', 'subsampling'], default='encoder')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, state = load(args.checkpoint)
    pcm, rate = sf.read(args.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:15*16000]
    mel, valid = features(pcm, state)
    expected = encode(model, mel, valid)
    frames = 192
    x = torch.zeros(1, 1, 80, frames*8)
    x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
    masks = [(torch.arange(frames*8//d) < (mel.shape[1]+d-1)//d).float()[None, None, :, None]
             for d in [2, 4, 8]]
    hidden = Subsampling(model).eval()(x, *masks)
    if args.stage == 'subsampling':
        module = Subsampling(model).eval()
        traced = torch.jit.trace(module, (x, *masks), check_trace=False)
        names = ['mel', 'mask1', 'mask2', 'mask3']
        program = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
            inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16)
                    for name, value in zip(names, [x, *masks])],
            outputs=[ct.TensorType(name='hidden', dtype=np.float16)], skip_model_load=True)
        config = optimization.OptimizationConfig(global_config=optimization.OpLinearQuantizerConfig(
            mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512))
        program = optimization.linear_quantize_weights(program, config)
        program.save(str(args.output/'subsampling.mlpackage'))
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(args.output/'subsampling.mlpackage'),
                        str(args.output), '--platform', 'watchos', '--deployment-target', '27.0'], check=True)
        return
    mask = torch.zeros(1, 1, 1, frames)
    mask[..., :expected.shape[1]] = 1
    encoder = Encoder(model, frames).eval()
    assert replace_silu(encoder) == 51
    projected, tokens = encoder(hidden, mask)
    target = model.encoder_projector(expected).transpose(1, 2).unsqueeze(2)
    rms = float(torch.linalg.vector_norm(projected[..., :expected.shape[1]]-target)/torch.linalg.vector_norm(target))
    assert rms < 1e-4, rms
    fixtures = dict(inputs={}, outputs={})
    for name, value in dict(hidden=hidden, valid=mask).items():
        value.numpy().tofile(args.output/(name+'.f32'))
        fixtures['inputs'][name] = name+'.f32'
    for name, value, categorical in [('encoded', projected, False), ('ctc_tokens', tokens, True)]:
        value.numpy().tofile(args.output/(name+'.f32'))
        fixtures['outputs'][name] = dict(file=name+'.f32', categorical=categorical)
    (args.output/'fixtures.json').write_text(json.dumps(fixtures, indent=2)+'\n')
    ids, _, _ = ctc(model, expected)
    report = dict(repository=REPOSITORY, revision=REVISION, frames=frames,
                  audio_seconds=len(pcm)/16000, valid_frames=expected.shape[1],
                  authoring_relative_rms=rms, source_ctc_ids=ids,
                  source_text=vocabulary(args.checkpoint).decode(ids))
    traced = torch.jit.trace(encoder, (hidden, mask), check_trace=False)
    mlmodel = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16)
                for name, value in dict(hidden=hidden, valid=mask).items()],
        outputs=[ct.TensorType(name=name, dtype=np.float16) for name in ['encoded', 'ctc_tokens']],
        skip_model_load=True)
    config = optimization.OptimizationConfig(global_config=None)
    quantized, preserved = [], []
    for function in mlmodel._mil_program.functions.values():
        for operation in function.operations:
            if operation.op_type != 'conv':
                continue
            weight_name = operation.weight.op.name
            if 'relative' in weight_name or '.conv.down.' in weight_name or '_conv_down_' in weight_name:
                preserved.append(operation.name)
            else:
                config.set_op_name(operation.name, optimization.OpLinearQuantizerConfig(
                    mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512))
                quantized.append(operation.name)
    assert quantized and preserved, (len(quantized), len(preserved),
        [(op.name, op.weight.op.name) for op in mlmodel._mil_program.functions['main'].operations if op.op_type == 'conv'][:12])
    report['quantized_convolutions'] = quantized
    report['fp16_convolutions'] = preserved
    mlmodel = optimization.linear_quantize_weights(mlmodel, config)
    mlmodel.save(str(args.output/'encoder.mlpackage'))
    (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(args.output/'encoder.mlpackage'),
                    str(args.output), '--platform', 'watchos', '--deployment-target', '27.0'], check=True)
    print('Saved diagnostic encoder and real-audio fixtures', flush=True)


if __name__ == '__main__':
    main()
