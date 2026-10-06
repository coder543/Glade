"""Bounded Core ML V2/Ultra diagnostic export using the specialized encoder.

Conversion never loads or hardware-compiles a Core ML model. Encoder cuts only
bound resident weights: every stage still attends to every valid frame in the
same complete chunk, using the full finite Fourier relative-position table.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import coremltools as ct
import coremltools.optimize.coreml as optimization
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import load, features, encode, decode, vocabulary, identity
from ane import Encoder, Subsampling
from activation import replace_silu, ExpSiLU


def write_floats(directory, tensors, filename):
    layout, offset = {}, 0
    with (directory / filename).open('wb') as stream:
        for name, tensor in tensors.items():
            value = tensor.detach().float().contiguous().numpy()
            layout[name] = dict(offset=offset, count=value.size, shape=list(value.shape))
            stream.write(value.tobytes())
            offset += value.size
    return layout


def convert(module, inputs, output, package, quantize):
    traced = torch.jit.trace(module, tuple(inputs.values()), check_trace=False)
    model = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16)
            for name, value in inputs.items()],
        outputs=[ct.TensorType(name=output, dtype=np.float16)], skip_model_load=True)
    quantized, preserved = [], []
    if quantize:
        config = optimization.OptimizationConfig(global_config=None)
        # Name weight constants directly. Core ML can deduplicate an all-zero
        # convolution bias with a normalization mean; configuring the consumer
        # would give that shared constant conflicting compression policies.
        for function in model._mil_program.functions.values():
            for operation in function.operations:
                if operation.op_type == 'const':
                    config.set_op_name(operation.name, None)
            for operation in function.operations:
                if operation.op_type != 'conv':
                    continue
                weight_name = operation.weight.op.name
                if 'relative' in weight_name or '.conv.down.' in weight_name or '_conv_down_' in weight_name or 'vad_head' in weight_name:
                    preserved.append(operation.name)
                else:
                    config.set_op_name(weight_name, optimization.OpLinearQuantizerConfig(
                        mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512))
                    quantized.append(operation.name)
        assert quantized
        if package.stem.startswith('encoder'):
            assert preserved, [(op.name, op.weight.op.name) for op in model._mil_program.functions['main'].operations if op.op_type=='conv'][:30]
        model = optimization.linear_quantize_weights(model, config)
    model.save(str(package))
    sizes = sum(path.stat().st_size for path in package.rglob('*') if path.is_file())
    del model, traced
    gc.collect()
    return dict(package=package.name, package_bytes=sizes,
        quantized_convolutions=quantized, fp16_convolutions=preserved)


class UltraSpeechHead(torch.nn.Module):
    """Native subsampling and speech head; no transcription encoder required."""
    def __init__(self, model):
        super().__init__()
        self.subsampling = Subsampling(model)
        self.vad_head = torch.nn.ModuleDict()
        for name in ['proj', 'ctx', 'out']:
            weight, bias = model.vad_weights[name+'.weight'], model.vad_weights[name+'.bias']
            layer = torch.nn.Conv2d(weight.shape[1], weight.shape[0], (1, weight.shape[2]),
                padding=(0, 2 if name == 'ctx' else 0))
            layer.weight = torch.nn.Parameter(weight.unsqueeze(2).clone())
            layer.bias = torch.nn.Parameter(bias.clone())
            self.vad_head[name] = layer
        self.activation = ExpSiLU()

    def forward(self, mel, mask1, mask2, mask3, valid):
        # Zero invalid linear-projection outputs before the contextual head.
        # The source includes one physical frontend padding frame; its linear
        # bias is nevertheless present, so valid is the physical frame mask.
        hidden = self.subsampling(mel, mask1, mask2, mask3)
        projected = self.activation(self.vad_head['proj'](hidden)) * valid
        contextual = self.activation(self.vad_head['ctx'](projected))
        return torch.sigmoid(self.vad_head['out'](contextual))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=192)
    parser.add_argument('--chunk-seconds', type=float, default=15)
    parser.add_argument('--layers-per-stage', type=int, default=4)
    parser.add_argument('--precision', choices=['w8a16', 'fp16'], default='w8a16')
    parser.add_argument('--in-memory-checkpoint', action='store_true')
    parser.add_argument('--encoder-loading', choices=['resident', 'one_stage_at_a_time'], default='resident')
    parser.add_argument('--specialization-strategy', choices=['default','fastPrediction'], default='fastPrediction')
    parser.add_argument('--resume', action='store_true', help='Reuse already converted packages in this candidate')
    args = parser.parse_args()
    assert args.frames > 0 and args.frames % 32 == 0
    assert 1 <= args.layers_per_stage <= 24 and 24 % args.layers_per_stage == 0
    assert 1 <= args.chunk_seconds <= (args.frames*8-1)/100
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(2)
    model, state = load(args.checkpoint, memory_map=not args.in_memory_checkpoint)
    repository, revision = identity(model)
    assert repository in ['nvidia/parakeet-tdt-0.6b-v2', 'moondream/parakeet-ultra']
    pcm, rate = sf.read(args.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    pcm = pcm[:int(args.chunk_seconds*16000)]
    mel, valid_mel = features(pcm, state)
    source = encode(model, mel, valid_mel)
    source_ids, source_times, source_durations = decode(model, source, return_durations=True)
    sp = vocabulary(args.checkpoint)
    print('Reference:', sp.decode(source_ids), flush=True)
    boundaries = list(range(0, 25, args.layers_per_stage))
    names = [f'encoder_{index}' for index in range(len(boundaries)-1)]
    metadata = dict(format='parakeet-tdt-coreml-v1', repository=repository, revision=revision,
        precision=args.precision, frame_buckets=[args.frames], mel_bins=128, encoder_width=1024,
        encoder_layers=24, decoder_width=640, decoder_layers=2,
        vocabulary_size=model.config.vocab_size, blank_id=model.config.blank_token_id,
        durations=[0,1,2,3,4], maximum_symbols_per_frame=10, frame_seconds=.08,
        relative_attention='full-fourier', accurate_silu=True,
        encoder_stage_boundaries=boundaries, encoder_stage_names=names,
        subsampling_valid_mask=getattr(model, 'mask_subsampling_strides_only', False),
        graphs=['subsampling.mlpackage']+[name+'.mlpackage' for name in names],
        encoder_output='encoded', frontend='parakeet-128-mel-v1', decoder_storage='float32')
    if repository == 'moondream/parakeet-ultra':
        assert args.chunk_seconds == 30 and args.frames >= 384
        metadata['vad'] = dict(block_seconds=120, hidden_size=128, context_kernel=5,
            threshold=.5, minimum_speech_seconds=.1, minimum_gap_seconds=.1,
            minimum_pause_seconds=.2, minimum_segment_seconds=1, maximum_segment_seconds=30)
        metadata['graphs'].append('vad.mlpackage')
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'runtime.json').write_text(json.dumps(dict(chunk_seconds=args.chunk_seconds,
        encoder_concurrency=1, recording_batch_size=8, decoder='cpu',
        encoder_loading=args.encoder_loading, compute_units='cpuAndNeuralEngine',
        prediction_api='async', specialization_strategy=args.specialization_strategy,
        chunk_policy='learned' if repository == 'moondream/parakeet-ultra' else 'fixed'), indent=2)+'\n')
    (args.output/'vocabulary.json').write_text(json.dumps([
        ' ⁇ ' if sp.is_unknown(i) else '' if sp.is_control(i) else sp.id_to_piece(i)
        for i in range(sp.get_piece_size())], ensure_ascii=False)+'\n')
    state['preprocessor.featurizer.fb'].numpy().tofile(args.output/'mel-filter.f32')
    state['preprocessor.featurizer.window'].numpy().tofile(args.output/'window.f32')
    decoder, lstm = model.decoder, model.decoder.lstm
    cpu = {'embedding_gates': torch.nn.functional.linear(decoder.embedding.weight,
        lstm.weight_ih_l0, lstm.bias_ih_l0+lstm.bias_hh_l0),
        'hh0':lstm.weight_hh_l0, 'ih1':lstm.weight_ih_l1, 'hh1':lstm.weight_hh_l1,
        'bias1':lstm.bias_ih_l1+lstm.bias_hh_l1,
        'project':decoder.decoder_projector.weight, 'project_bias':decoder.decoder_projector.bias,
        'head':model.joint.head.weight, 'head_bias':model.joint.head.bias}
    layout = write_floats(args.output, cpu, 'decoder.f32')
    (args.output/'decoder.json').write_text(json.dumps(layout, indent=2)+'\n')
    del cpu
    x = torch.zeros(1,1,128,args.frames*8)
    x[..., :mel.shape[1]] = mel.transpose(1,2).unsqueeze(1)
    mask_frames = int(valid_mel.sum()) if metadata['subsampling_valid_mask'] else mel.shape[1]
    masks = [((torch.arange(args.frames*8//divisor)<(mask_frames+divisor-1)//divisor)
        .float()[None,None,:,None]) for divisor in [2,4,8]]
    valid = torch.zeros(1,1,1,args.frames)
    valid[..., :source.shape[1]] = 1
    report = dict(repository=repository, revision=revision, fixture_samples=len(pcm),
        valid_frames=source.shape[1], source_text=sp.decode(source_ids), source_token_ids=source_ids,
        source_token_frames=source_times, source_token_durations=source_durations, stages=[])
    fixtures = args.output/'fixtures'
    fixtures.mkdir(exist_ok=args.resume)
    mel.numpy().tofile(fixtures/'mel-time-major.f32')
    source.numpy().tofile(fixtures/'source-encoded-time-major.f32')
    inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2])
    subsampling = Subsampling(model).eval()
    hidden = subsampling(*inputs.values())
    specifications = []
    def save_fixture(name, inputs, output, output_name='hidden'):
        directory = fixtures/name
        directory.mkdir(exist_ok=args.resume)
        specification = dict(model=name, inputs={}, outputs={})
        for key, value in inputs.items():
            value.contiguous().numpy().tofile(directory/(key+'.f32'))
            specification['inputs'][key] = key+'.f32'
        output.contiguous().numpy().tofile(directory/(output_name+'.f32'))
        specification['outputs'][output_name] = dict(file=output_name+'.f32', shape=list(output.shape), categorical=False)
        (directory/'fixtures.json').write_text(json.dumps(specification, indent=2)+'\n')
        specifications.append(specification)
    save_fixture('subsampling', inputs, hidden)
    begin = time.perf_counter()
    package = args.output/'subsampling.mlpackage'
    stage = dict(package=package.name, package_bytes=sum(p.stat().st_size for p in package.rglob('*') if p.is_file()), reused=True) if args.resume and package.exists() else convert(subsampling, inputs, 'hidden', package, args.precision=='w8a16')
    stage['conversion_seconds'] = time.perf_counter()-begin
    report['stages'].append(stage)
    del subsampling, inputs
    gc.collect()
    for index, (first,last) in enumerate(zip(boundaries, boundaries[1:])):
        name = names[index]
        module = Encoder(model, args.frames, start=first, stop=last, relative_attention='fourier').eval()
        assert replace_silu(module) == (last-first)*3
        inputs = dict(hidden=hidden, valid=valid)
        actual = module(**inputs)
        save_fixture(name, inputs, actual, 'encoded')
        begin = time.perf_counter()
        package = args.output/(name+'.mlpackage')
        stage = dict(package=package.name, package_bytes=sum(p.stat().st_size for p in package.rglob('*') if p.is_file()), reused=True) if args.resume and package.exists() else convert(module, inputs, 'encoded', package, args.precision=='w8a16')
        stage.update(first_layer=first, last_layer=last, conversion_seconds=time.perf_counter()-begin)
        report['stages'].append(stage)
        hidden = actual
        (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
        print('Saved', name, 'bytes', stage['package_bytes'], flush=True)
        del module, inputs, actual
        gc.collect()
    if repository == 'moondream/parakeet-ultra':
        module = UltraSpeechHead(model).eval()
        physical_frames = (mel.shape[1]+7)//8
        physical = torch.zeros(1,1,1,args.frames)
        physical[..., :physical_frames] = 1
        inputs = dict(mel=x, mask1=masks[0], mask2=masks[1], mask3=masks[2], valid=physical)
        actual = module(**inputs)
        # Independently evaluate the published head in its original 1D layout.
        source_hidden = Subsampling(model).eval()(x, *masks)
        source_projected = torch.nn.functional.silu(torch.nn.functional.conv1d(
            source_hidden.squeeze(2), model.vad_weights['proj.weight'], model.vad_weights['proj.bias']))
        source_projected = source_projected[..., :physical_frames]
        source_context = torch.nn.functional.silu(torch.nn.functional.conv1d(source_projected,
            model.vad_weights['ctx.weight'], model.vad_weights['ctx.bias'], padding=2))
        expected = torch.nn.functional.conv1d(source_context,model.vad_weights['out.weight'],
            model.vad_weights['out.bias']).sigmoid()
        vad_error = float((actual.squeeze(2)[..., :physical_frames]-expected).abs().max())
        assert vad_error < 1e-5, vad_error
        save_fixture('vad', inputs, actual, 'probabilities')
        package = args.output/'vad.mlpackage'
        begin = time.perf_counter()
        stage = dict(package=package.name, package_bytes=sum(p.stat().st_size for p in package.rglob('*') if p.is_file()), reused=True) if args.resume and package.exists() else convert(module, inputs, 'probabilities', package, args.precision=='w8a16')
        stage['conversion_seconds'] = time.perf_counter()-begin
        report['stages'].append(stage)
        report['vad_authoring_max_absolute'] = vad_error
        print('Saved native speech head', stage['package_bytes'], 'authoring max', vad_error, flush=True)
        del module, inputs, actual, source_hidden, source_projected, source_context, expected
        gc.collect()
    target = source.transpose(1,2).unsqueeze(2)
    rms = float(torch.linalg.vector_norm(hidden[..., :source.shape[1]]-target)/torch.linalg.vector_norm(target))
    assert torch.isfinite(hidden).all() and rms < 1e-4, rms
    ids, times, durations = decode(model, hidden.squeeze(2).transpose(1,2)[:, :source.shape[1]], return_durations=True)
    assert ids == source_ids and times == source_times and durations == source_durations
    report.update(authoring_relative_rms=rms, authoring_tokens_exact=True,
        package_bytes=sum(stage['package_bytes'] for stage in report['stages']),
        decoder_bytes=(args.output/'decoder.f32').stat().st_size,
        largest_stage_package_bytes=max(stage['package_bytes'] for stage in report['stages']))
    (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Authoring parity', rms, 'exact TDT tokens/times/durations', flush=True)


if __name__ == '__main__':
    main()
