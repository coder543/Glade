"""Export an experimental portable Core ML diarization bundle for watchOS.

Uses the existing qualified authoring graph and independent Transformers oracle.
Conversion never compiles or predicts a Core ML model; run validate_coreml.py
separately when the shared machine's inference/build slot is available.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from ane import Encoder, linear
from reference import load, audio_chunks, REPOSITORY, REVISION, TRANSFORMERS_COMMIT, PROFILES


def relative_rms(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.linalg.vector_norm(actual-expected) / torch.linalg.vector_norm(expected).clamp_min(1e-12))


def convert(module, inputs, input_names, output_name):
    import coremltools as ct
    traced = torch.jit.trace(module, inputs, check_trace=False)
    return ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16)
                for name, value in zip(input_names, inputs)],
        outputs=[ct.TensorType(name=output_name, dtype=np.float16)], skip_model_load=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--profile', choices=PROFILES, default='fast32')
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='fp16')
    parser.add_argument('--seconds', type=float, default=40)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fp16-output', type=Path, help='Also retain the uncompressed baseline bundle before W8 conversion')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, processor = load(args.checkpoint, args.profile)
    pcm, rate = sf.read(args.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:round(args.seconds*rate)]
    new_frames = PROFILES[args.profile]
    capacity = ((264+40+new_frames+4+31)//32)*32
    module = Encoder(model, capacity).eval()
    project = linear(model.model.audio_tower.embedder.projection).eval()
    captures = []
    def capture(module, inputs, kwargs, output):
        captures.append((kwargs['inputs_embeds'].detach().clone(), output.last_hidden_state.detach().clone()))
    hook = model.model.register_forward_hook(capture, with_kwargs=True)
    cache = None
    fixtures = []
    all_logits = []
    for index, inputs in enumerate(audio_chunks(processor, pcm)):
        output = model(**inputs, speaker_cache=cache)
        cache = output.speaker_cache
        assert len(captures) == 1, (index, len(captures))
        hidden, source_hidden = captures.pop()
        expected = model.classifier(source_hidden)
        valid_count = hidden.shape[1]
        x = F.pad(hidden.transpose(1, 2).unsqueeze(2), (0, capacity-valid_count))
        valid = torch.zeros(1, 1, 1, capacity); valid[..., :valid_count] = 1
        actual = module(x, valid).permute(0, 3, 2, 1).reshape(1, capacity*8, 8)[:, :valid_count*8]
        error = relative_rms(actual, expected)
        assert error < 1e-4, (index, error)
        mel = inputs.input_features
        stack = F.pad(mel, (0, 0, 0, -mel.shape[1] % 8)).reshape(1, -1, 1024)
        projected = project(stack.transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)
        projection_error = relative_rms(projected, model.model.audio_tower.embedder(mel))
        assert projection_error < 1e-5
        if index in [0, 1, 4, 12]:
            directory = args.output / 'fixtures' / str(index)
            directory.mkdir(parents=True)
            x.numpy().tofile(directory/'hidden.f32')
            valid.numpy().tofile(directory/'valid.f32')
            expected.numpy().tofile(directory/'logits.f32')
            stacked = F.pad(stack.transpose(1, 2).unsqueeze(2), (0, new_frames+4-stack.shape[1]))
            stacked.numpy().tofile(directory/'stacked.f32')
            projected.numpy().tofile(directory/'projected.f32')
            fixtures.append(dict(index=index, valid_positions=valid_count, embedding_positions=stack.shape[1],
                source_relative_rms=error, projection_relative_rms=projection_error,
                compressed=cache.is_compressed if cache else False))
        all_logits.append(output.logits)
        print('Source/authoring', index, valid_count, 'relative RMS', error,
              'compressed', cache.is_compressed if cache else False, flush=True)
    hook.remove()
    joined = torch.cat(all_logits, 1)
    joined.numpy().tofile(args.output/'reference-logits.f32')
    processor.feature_extractor.mel_filters.numpy().tofile(args.output/'mel-filter.f32')
    torch.hann_window(400, periodic=False).numpy().tofile(args.output/'window.f32')
    model.silence_embeds.float().numpy().tofile(args.output/'silence.f32')
    parameter_count = sum(p.numel() for p in module.parameters()) + sum(p.numel() for p in project.parameters())
    metadata = dict(format='nemotron3-diarization-coreml-v1', repository=REPOSITORY,
        revision=REVISION, transformers_commit=TRANSFORMERS_COMMIT, profile=args.profile,
        precision=args.precision, chunk_frames=new_frames, right_context_frames=4,
        speaker_cache_frames=264, fifo_frames=40, cache_update_frames=40,
        encoder_capacity=capacity, embedding_capacity=new_frames+4,
        hidden_size=512, speakers=8, subsampling_factor=8, sample_rate=16000,
        hop_samples=160, prediction_score_threshold=0.25, latest_frames_score_boost=0.05,
        strong_boost_rate=0.75, weak_boost_rate=1.5, min_positive_scores_rate=0.5,
        silence_frames_per_speaker=1, query_tile=0, fused_qkv=False,
        graphs=['embedding.mlpackage', 'encoder.mlpackage'],
        frontend='nemotron-128-mel-v1', parameter_count=parameter_count)
    report = dict(samples=len(pcm), frames=joined.shape[1], fixtures=fixtures,
        cache_compressed=cache.is_compressed if cache else False,
        scope='Numerical source/conversion agreement, not human-annotated diarization quality.')
    (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    for name in ['LICENSE', 'NOTICE']:
        if (args.checkpoint/name).exists():
            shutil.copy2(args.checkpoint/name, args.output/name)
    del model, processor, captures, all_logits, joined, projected, source_hidden, expected
    gc.collect()
    # Keep a single graph in the converter at once on the 16 GB development Mac.
    embedding = convert(project, (torch.zeros(1,1024,1,new_frames+4),), ['stacked'], 'hidden')
    embedding.save(str(args.output/'embedding.mlpackage'))
    del embedding, project
    gc.collect()
    encoder = convert(module, (x, valid), ['hidden', 'valid'], 'logits')
    del module
    gc.collect()
    policy = dict(profile='coreml', compute_units='cpuAndNeuralEngine', prediction_api='async',
        specialization_strategy='fastPrediction', encoder_concurrency=1,
        state='source-arrival-order-speaker-cache-and-fifo', experimental=True)
    if args.fp16_output:
        assert args.precision == 'w8a16'
        args.fp16_output.mkdir(parents=True, exist_ok=False)
        for name in ['embedding.mlpackage', 'fixtures']:
            shutil.copytree(args.output/name, args.fp16_output/name)
        for path in args.output.iterdir():
            if path.is_file():
                shutil.copy2(path, args.fp16_output/path.name)
        encoder.save(str(args.fp16_output/'encoder.mlpackage'))
        baseline = dict(metadata, precision='fp16')
        baseline['package_bytes'] = sum(p.stat().st_size for p in args.fp16_output.rglob('*')
                                       if p.is_file() and '.mlpackage' in str(p))
        (args.fp16_output/'metadata.json').write_text(json.dumps(baseline, indent=2)+'\n')
        (args.fp16_output/'runtime.json').write_text(json.dumps(policy, indent=2)+'\n')
        print('Saved FP16 baseline', args.fp16_output, flush=True)
    if args.precision == 'w8a16':
        import coremltools.optimize.coreml as optimization
        config = optimization.OptimizationConfig(global_config=None)
        quantized, preserved = [], []
        for operation in encoder._mil_program.functions['main'].operations:
            if operation.op_type != 'conv':
                continue
            weight_name = operation.weight.op.name
            # Preserve the upsampler and small task-sensitive classifier path,
            # matching the existing Core AI W8 authoring policy.
            if any(name in weight_name.replace('.', '_') for name in ['project_weight', 'upsample_weight', 'head_weight', 'classifier_weight']):
                preserved.append(operation.name)
            else:
                config.set_op_name(operation.name, optimization.OpLinearQuantizerConfig(
                    mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512))
                quantized.append(operation.name)
        assert len(preserved) == 4 and len(quantized) == 31*6, (preserved, len(quantized))
        metadata['quantized_convolutions'] = len(quantized)
        metadata['fp16_convolutions'] = preserved
        encoder = optimization.linear_quantize_weights(encoder, config)
    encoder.save(str(args.output/'encoder.mlpackage'))
    metadata['package_bytes'] = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file() and '.mlpackage' in str(p))
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'runtime.json').write_text(json.dumps(policy, indent=2)+'\n')
    print('Saved portable Core ML bundle', args.output, flush=True)


if __name__ == '__main__':
    main()
