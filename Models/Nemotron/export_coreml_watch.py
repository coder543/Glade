"""Experimental bounded Core ML English streaming ASR export.

Preserves the qualified 1.12-second cadence, all projected attention history,
causal convolution/subsampling state and recurrent RNN-T decoder state. Encoder
cuts only bound loaded graph weights. No Core ML load/compile/prediction occurs
here; skip_model_load=True leaves device compilation to an explicit benchmark.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import coremltools as ct
import coremltools.optimize.coreml as optimization
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from checkpoint import load
from encoder import Block, linear
from subsampling import Subsampling
from reference import transcribe


class EncoderStage(nn.Module):
    def __init__(self, model, first, last, query=14):
        super().__init__()
        self.blocks = nn.ModuleList([Block(layer, history=70, query=query)
            for layer in model.encoder.layers[first:last]])
        self.project = linear(model.encoder_projector) if last == 24 else nn.Identity()

    def forward(self, hidden, keys, values, convolutions, mask):
        next_keys, next_values, next_convolutions = [], [], []
        for index, block in enumerate(self.blocks):
            hidden, key, value, convolution = block(hidden, keys[index:index+1],
                values[index:index+1], convolutions[index:index+1], mask)
            next_keys.append(key); next_values.append(value); next_convolutions.append(convolution)
        return self.project(hidden), torch.cat(next_keys, 0), torch.cat(next_values, 0), torch.cat(next_convolutions, 0)


def relative_rms(actual, expected):
    denominator = torch.linalg.vector_norm(expected)
    return float(torch.linalg.vector_norm(actual-expected)/denominator.clamp(min=1e-10))


def convert(module, inputs, output_names, package, quantize):
    traced = torch.jit.trace(module, tuple(inputs.values()), check_trace=False)
    model = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16)
            for name, value in inputs.items()],
        outputs=[ct.TensorType(name=name, dtype=np.float16) for name in output_names],
        skip_model_load=True)
    quantized, preserved = [], []
    if quantize:
        config = optimization.OptimizationConfig(global_config=None)
        for function in model._mil_program.functions.values():
            for operation in function.operations:
                if operation.op_type == 'const':
                    config.set_op_name(operation.name, None)
            for operation in function.operations:
                if operation.op_type != 'conv':
                    continue
                weight_name = operation.weight.op.name
                # The finite relative-position reconstruction and small final
                # projector retain FP16, matching the qualified Core AI policy.
                if 'relative' in weight_name or weight_name.startswith('project'):
                    preserved.append(operation.name)
                else:
                    config.set_op_name(weight_name, optimization.OpLinearQuantizerConfig(
                        mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512))
                    quantized.append(operation.name)
        assert quantized, 'No eligible learned convolution weights'
        expected_preserved = len(module.blocks)*16 + int(isinstance(module.project, nn.Conv2d))
        assert len(preserved) == expected_preserved, (package.name,len(preserved),expected_preserved)
        model = optimization.linear_quantize_weights(model, config)
    model.save(str(package))
    size = sum(path.stat().st_size for path in package.rglob('*') if path.is_file())
    del traced, model
    gc.collect()
    return dict(package=package.name, package_bytes=size,
        quantized_convolutions=quantized, fp16_convolutions=preserved)


def write_decoder(model, output):
    decoder, lstm = model.decoder, model.decoder.lstm
    tensors = dict(embedding_gates=F.linear(decoder.embedding.weight,
        lstm.weight_ih_l0, lstm.bias_ih_l0+lstm.bias_hh_l0),
        hh0=lstm.weight_hh_l0, ih1=lstm.weight_ih_l1, hh1=lstm.weight_hh_l1,
        bias1=lstm.bias_ih_l1+lstm.bias_hh_l1,
        project=decoder.decoder_projector.weight, project_bias=decoder.decoder_projector.bias,
        head=model.joint.head.weight, head_bias=model.joint.head.bias)
    offset, layout = 0, {}
    with (output/'decoder.f32').open('wb') as stream:
        for name, value in tensors.items():
            value = value.detach().float().contiguous().numpy()
            layout[name] = dict(offset=offset, count=value.size, shape=list(value.shape))
            stream.write(value.tobytes()); offset += value.size
    (output/'decoder.json').write_text(json.dumps(layout, indent=2)+'\n')


def fixture(directory, name, inputs, outputs):
    destination = directory/name
    destination.mkdir(parents=True, exist_ok=True)
    specification = dict(model=name, inputs={}, input_shapes={}, outputs={})
    for section, values in [('inputs', inputs), ('outputs', outputs)]:
        for key, value in values.items():
            value = value.detach().float().contiguous()
            filename = key+'.f32'
            value.numpy().tofile(destination/filename)
            if section == 'inputs':
                specification['inputs'][key] = filename
                specification['input_shapes'][key] = list(value.shape)
            else:
                specification['outputs'][key] = dict(file=filename, shape=list(value.shape), categorical=False)
    (destination/'fixtures.json').write_text(json.dumps(specification, indent=2)+'\n')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layers-per-stage', type=int, default=4)
    parser.add_argument('--query-positions', type=int, choices=[7,14], default=14,
        help='Model-native 560-ms or 1120-ms cadence; exported as a separate candidate')
    parser.add_argument('--only-graph', action='append',
        help='Export selected graphs for specialization probes, not a deployable bundle')
    parser.add_argument('--precision', choices=['w8a16', 'fp16'], default='w8a16')
    parser.add_argument('--steps', type=int, default=12, help='FP32 source parity updates, including history rollover')
    parser.add_argument('--resume', action='store_true', help='Reuse packages already converted in this candidate')
    args = parser.parse_args()
    assert 1 <= args.layers_per_stage <= 24 and 24 % args.layers_per_stage == 0
    query = args.query_positions
    first_frames, subsequent_frames = query*8-7, query*8
    assert args.steps > (70+query-1)//query, 'Cover attention-cache rollover'
    args.output.mkdir(parents=True, exist_ok=args.resume)
    previous_metadata = (json.loads((args.output/'metadata.json').read_text())
        if args.resume and (args.output/'metadata.json').exists() else None)
    if previous_metadata is not None:
        expected = dict(format='nemotron-rnnt-streaming-coreml-v1',
            repository='nvidia/nemotron-speech-streaming-en-0.6b', precision=args.precision,
            encoder_stage_boundaries=list(range(0,25,args.layers_per_stage)), decoder_backend='cpu',
            decoder_joint_batch_size=query, query_positions=query, subsampling_cache_layout='frequency-last')
        assert all(previous_metadata.get(key) == value for key,value in expected.items()), \
            'Refusing to overwrite or reuse an incompatible existing candidate'
    torch.set_num_threads(2)
    model, processor, repository, revision = load(args.checkpoint)
    if previous_metadata is not None:
        assert previous_metadata['revision'] == revision, 'Refusing to reuse packages from another source revision'
    assert repository == 'nvidia/nemotron-speech-streaming-en-0.6b'
    assert model.encoder.config.sliding_window-1 == 70
    assert len(model.encoder.layers) == 24 and not hasattr(model, 'prompt_projector')
    pcm, rate = sf.read(args.audio, dtype='float32')
    assert rate == 16000 and pcm.ndim == 1
    mel = processor(pcm, sampling_rate=rate, return_tensors='pt').input_features
    assert mel.shape[1] >= first_frames+(args.steps-1)*subsequent_frames
    source_reference = transcribe(model, processor, repository, revision, args.audio, 'en', query_positions=query)
    (args.output/'reference-transcript.json').write_text(json.dumps(source_reference, indent=2)+'\n')
    processor.feature_extractor.mel_filters.numpy().tofile(args.output/'mel-filter.f32')
    torch.hann_window(400, periodic=False).numpy().tofile(args.output/'window.f32')
    tokens = processor.tokenizer
    vocabulary = ['' if index in tokens.all_special_ids else tokens.convert_ids_to_tokens(index)
        for index in range(model.config.vocab_size)]
    (args.output/'vocabulary.json').write_text(json.dumps(vocabulary, ensure_ascii=False)+'\n')
    write_decoder(model, args.output)
    for name in ['LICENSE', 'NOTICE']:
        if (args.checkpoint/name).exists():
            import shutil
            shutil.copy2(args.checkpoint/name, args.output/name)
    boundaries = list(range(0, 25, args.layers_per_stage))
    stage_names = [f'encoder_{index}' for index in range(len(boundaries)-1)]
    names = ['subsampling_first','subsampling_subsequent']+stage_names
    selected = set(args.only_graph or names)
    assert selected.issubset(names) and selected, 'Unknown graph requested'
    metadata = dict(format='nemotron-rnnt-streaming-coreml-v1', repository=repository, revision=revision,
        precision=args.precision, chunk_milliseconds=query*80, query_positions=query, history_positions=70,
        cache_history_positions=70, first_mel_frames=first_frames, subsequent_mel_frames=subsequent_frames,
        encoder_width=1024, encoder_layers=24, decoder_hidden_size=640, decoder_layers=2,
        blank_id=model.config.blank_token_id, vocabulary_size=model.config.vocab_size,
        maximum_symbols_per_frame=model.config.max_symbols_per_step, decoder_backend='cpu',
        decoder_joint_batch_size=query, encoder_stage_boundaries=boundaries, encoder_stage_names=stage_names,
        subsampling_cache_layout='frequency-last', supported_locales=['en'],
        graphs=[name+'.mlpackage' for name in names if name in selected],
        relative_attention='full-fourier', accurate_silu=True, experimental=True)
    if previous_metadata is not None:
        identity_fields = ['format','repository','revision','precision','chunk_milliseconds','query_positions',
            'history_positions','cache_history_positions','encoder_stage_boundaries','encoder_stage_names',
            'subsampling_cache_layout','decoder_backend','decoder_joint_batch_size','graphs']
        assert all(previous_metadata.get(key) == metadata[key] for key in identity_fields), \
            'Refusing to reuse packages from another source, precision, geometry or policy; select a new candidate directory'
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'runtime.json').write_text(json.dumps(dict(encoder_loading='resident',
        decoder='cpu', decoder_joint_batch_size=query, compute_units='cpuAndNeuralEngine',
        prediction_api='async', specialization_strategy='fastPrediction', streaming_cadence_milliseconds=query*80), indent=2)+'\n')
    modules = [EncoderStage(model, first, last, query=query).eval() for first,last in zip(boundaries,boundaries[1:])]
    subsamplers = {first: Subsampling(model, first, compact_caches=True).eval() for first in [True,False]}
    keys = torch.zeros(24,1024,1,70); values = torch.zeros_like(keys)
    convolutions = torch.zeros(24,1024,1,8)
    subsampling = [torch.zeros(1,1,1,131),torch.zeros(1,256,1,68),torch.zeros(1,256,1,36)]
    oracle_keys = oracle_padding = None
    captured = []
    hook = model.encoder.layers[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
    cursor, reports, conversion_inputs = 0, [], {}
    for step in range(args.steps):
        first = step == 0
        frames = first_frames if first else subsequent_frames
        source_mel = mel[:,cursor:cursor+frames]
        source = model.get_audio_features(input_features=source_mel, use_cache=True,
            past_key_values=oracle_keys, padding_cache=oracle_padding, num_lookahead_tokens=query-1)
        oracle_keys, oracle_padding = source.past_key_values, source.padding_cache
        expected_hidden = captured.pop().transpose(1,2).unsqueeze(2).contiguous()
        name = 'subsampling_first' if first else 'subsampling_subsequent'
        inputs = dict(mel=source_mel.transpose(1,2).unsqueeze(1).contiguous(),
            cache0=subsampling[0],cache1=subsampling[1],cache2=subsampling[2])
        hidden, *next_subsampling = subsamplers[first](*inputs.values())
        subsampling_error = relative_rms(hidden,expected_hidden)
        assert subsampling_error < 1e-5, (step,subsampling_error)
        if step in [0,1,5,11]:
            fixture(args.output/'fixtures'/str(step), name, inputs,
                dict(hidden=hidden,next0=next_subsampling[0],next1=next_subsampling[1],next2=next_subsampling[2]))
        conversion_inputs.setdefault(name, inputs)
        subsampling = next_subsampling
        mask = torch.zeros(1,70+query,1,1); mask[:,:70-min(70,step*query)] = -40000
        next_keys, next_values, next_convolutions = [], [], []
        for index, (first_layer,last_layer) in enumerate(zip(boundaries,boundaries[1:])):
            inputs = dict(hidden=hidden,keys=keys[first_layer:last_layer],values=values[first_layer:last_layer],
                convolutions=convolutions[first_layer:last_layer],mask=mask)
            hidden, k, v, c = modules[index](*inputs.values())
            if step in [0,1,5,11]:
                fixture(args.output/'fixtures'/str(step),stage_names[index],inputs,
                    dict(encoded=hidden,next_keys=k,next_values=v,next_convolutions=c))
            conversion_inputs.setdefault(stage_names[index],inputs)
            next_keys.append(k); next_values.append(v); next_convolutions.append(c)
        keys,values,convolutions = map(lambda parts:torch.cat(parts,0), [next_keys,next_values,next_convolutions])
        expected = source.pooler_output.transpose(1,2).unsqueeze(2)
        error = relative_rms(hidden,expected)
        assert torch.isfinite(hidden).all() and error < 1e-4, (step,error)
        reports.append(dict(step=step,encoder_relative_rms=error,subsampling_relative_rms=subsampling_error,
            history_positions=min(70,step*query)))
        print('FP32 streaming parity',step,'encoder',error,'subsampling',subsampling_error,flush=True)
        cursor += frames
    hook.remove()
    report = dict(repository=repository,revision=revision,authoring_steps=reports,
        source_transcript=source_reference,stages=[],scope='Source/authoring and eventual Core ML numerical checks; no hardware-placement claim')
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,module in [(name,subsamplers[name=='subsampling_first']) for name in ['subsampling_first','subsampling_subsequent']]+list(zip(stage_names,modules)):
        if name not in selected:
            continue
        package=args.output/(name+'.mlpackage')
        begin=time.perf_counter()
        if args.resume and package.exists():
            record=dict(package=package.name,package_bytes=sum(p.stat().st_size for p in package.rglob('*') if p.is_file()),reused=True)
        else:
            output_names=['hidden','next0','next1','next2'] if name.startswith('subsampling') else ['encoded','next_keys','next_values','next_convolutions']
            record=convert(module,conversion_inputs[name],output_names,package,args.precision=='w8a16' and name.startswith('encoder'))
        record['conversion_seconds']=time.perf_counter()-begin
        report['stages'].append(record)
        (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Saved',name,'package bytes',record['package_bytes'],flush=True)
    report['package_bytes']=sum(record['package_bytes'] for record in report['stages'])
    report['decoder_bytes']=(args.output/'decoder.f32').stat().st_size
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
