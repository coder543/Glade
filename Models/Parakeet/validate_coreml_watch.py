"""Explicit native Core ML qualification; run only under the measurement lock.

Replay isolated FP32 fixtures and the complete staged pipeline, including the
unchanged host TDT decoder. Initial model load, first prediction, and pipeline
prediction are reported separately. The default compute policy is CPU only.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import coremltools as ct
import numpy as np
import torch
from torch.nn import functional as F


def rms(actual, expected):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    return float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-30))


@torch.inference_mode()
def decode(directory, encoded, valid):
    layout = json.loads((directory/'decoder.json').read_text())
    raw = np.fromfile(directory/'decoder.f32', dtype=np.float32)
    weights = {name:torch.from_numpy(raw[item['offset']:item['offset']+item['count']].reshape(item['shape']))
        for name,item in layout.items()}
    vocabulary = json.loads((directory/'vocabulary.json').read_text())
    vocabulary_size = len(vocabulary)+1
    blank = vocabulary_size-1
    h = [torch.zeros(640),torch.zeros(640)]
    c = [torch.zeros(640),torch.zeros(640)]
    previous, frame, at_frame = blank, 0, 0
    predicted = None
    tokens, times, durations = [], [], []
    encoded = torch.from_numpy(np.asarray(encoded, dtype=np.float32).reshape(640,-1))
    while frame < valid:
        if predicted is None or previous != blank:
            gates = F.linear(h[0], weights['hh0'])+weights['embedding_gates'][previous]
            for layer in range(2):
                if layer:
                    gates = F.linear(h[0], weights['ih1'])+F.linear(h[1],weights['hh1'])+weights['bias1']
                i,f,g,o = gates.chunk(4)
                c[layer] = f.sigmoid()*c[layer]+i.sigmoid()*g.tanh()
                h[layer] = o.sigmoid()*c[layer].tanh()
            predicted = F.linear(h[1], weights['project'], weights['project_bias'])
        logits = F.linear((encoded[:,frame]+predicted).relu(), weights['head'], weights['head_bias'])
        previous = int(logits[:vocabulary_size].argmax())
        duration = int(logits[vocabulary_size:].argmax())
        if previous != blank:
            tokens.append(previous); times.append(frame); durations.append(duration)
        elif duration == 0:
            duration = 1
        at_frame += 1
        if at_frame >= 10 and duration == 0:
            duration = 1
        if duration:
            at_frame = 0
        frame += duration
    return dict(token_ids=tokens, token_frames=times, token_durations=durations,
        text=''.join(vocabulary[token] for token in tokens).replace('▁',' ').strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compute', choices=['cpu','ane'], default='cpu')
    parser.add_argument('--maximum-relative-rms', type=float, default=.1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    metadata = json.loads((args.bundle/'metadata.json').read_text())
    reference = json.loads((args.bundle/'reference.json').read_text())
    assert metadata['format'] == 'parakeet-tdt-coreml-v1'
    units = ct.ComputeUnit.CPU_ONLY if args.compute=='cpu' else ct.ComputeUnit.CPU_AND_NE
    names = ['subsampling']+metadata['encoder_stage_names']
    report = dict(compute=args.compute, repository=metadata['repository'], revision=metadata['revision'],
        complete=False, stages=[])
    hidden = None
    for name in names:
        fixture = args.bundle/'fixtures'/name
        spec = ct.models.utils.load_spec(str(args.bundle/(name+'.mlpackage')))
        fixture_index = json.loads((fixture/'fixtures.json').read_text())
        inputs = {}
        for input_spec in spec.description.input:
            item = fixture_index['inputs'][input_spec.name]
            filename = item['file'] if isinstance(item,dict) else item
            value = np.fromfile(fixture/filename, dtype=np.float32).reshape(list(input_spec.type.multiArrayType.shape))
            inputs[input_spec.name] = value.astype(np.float16)
        output_name = 'hidden' if name=='subsampling' else 'encoded'
        expected_item = fixture_index['outputs'][output_name]
        expected_shape = list(spec.description.output[0].type.multiArrayType.shape)
        expected = np.fromfile(fixture/expected_item['file'],dtype=np.float32).reshape(expected_shape)
        begin = time.perf_counter()
        model = ct.models.MLModel(str(args.bundle/(name+'.mlpackage')), compute_units=units,
            optimization_hints={'specializationStrategy':ct.SpecializationStrategy.Default})
        load_seconds = time.perf_counter()-begin
        begin = time.perf_counter()
        isolated = model.predict(inputs)[output_name]
        first_prediction_seconds = time.perf_counter()-begin
        isolated_rms = rms(isolated, expected)
        pipeline_inputs = dict(inputs)
        if hidden is not None:
            pipeline_inputs['hidden'] = hidden.astype(np.float16)
        begin = time.perf_counter()
        hidden = model.predict(pipeline_inputs)[output_name]
        pipeline_seconds = time.perf_counter()-begin
        pipeline_rms = rms(hidden, expected)
        report['stages'].append(dict(name=name, load_seconds=load_seconds,
            first_prediction_seconds=first_prediction_seconds, isolated_relative_rms=isolated_rms,
            pipeline_prediction_seconds=pipeline_seconds, pipeline_relative_rms=pipeline_rms))
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(name, 'isolated RMS',isolated_rms,'pipeline RMS',pipeline_rms,flush=True)
        assert isolated_rms < args.maximum_relative_rms and pipeline_rms < args.maximum_relative_rms
        del model, isolated, inputs, pipeline_inputs
        gc.collect()
    valid = reference['valid_frames']
    source = np.fromfile(args.bundle/'fixtures'/'source-encoded-time-major.f32',dtype=np.float32).reshape(1,valid,640)
    report['source_encoder_relative_rms'] = rms(hidden[...,:valid].squeeze(2).transpose(0,2,1),source)
    report['source_decoder'] = decode(args.bundle,source.transpose(0,2,1),valid)
    assert report['source_decoder']['token_ids'] == reference['source_token_ids']
    assert report['source_decoder']['token_frames'] == reference['source_token_frames']
    assert report['source_decoder']['token_durations'] == reference['source_token_durations']
    report['native_decoder'] = decode(args.bundle,hidden,valid)
    report['tokens_exact'] = report['native_decoder']['token_ids'] == reference['source_token_ids']
    report['times_exact'] = report['native_decoder']['token_frames'] == reference['source_token_frames']
    report['durations_exact'] = report['native_decoder']['token_durations'] == reference['source_token_durations']
    if metadata.get('vad'):
        fixture = args.bundle/'fixtures'/'vad'
        fixture_index = json.loads((fixture/'fixtures.json').read_text())
        spec = ct.models.utils.load_spec(str(args.bundle/'vad.mlpackage'))
        inputs = {item.name:np.fromfile(fixture/fixture_index['inputs'][item.name],dtype=np.float32)
            .reshape(list(item.type.multiArrayType.shape)).astype(np.float16) for item in spec.description.input}
        expected_item = fixture_index['outputs']['probabilities']
        expected = np.fromfile(fixture/expected_item['file'],dtype=np.float32).reshape(expected_item['shape'])
        model = ct.models.MLModel(str(args.bundle/'vad.mlpackage'),compute_units=units,
            optimization_hints={'specializationStrategy':ct.SpecializationStrategy.Default})
        native = model.predict(inputs)['probabilities']
        valid_probabilities = reference['valid_frames']
        report['vad'] = dict(relative_rms=rms(native,expected),
            mean_absolute=float(np.abs(native[...,:valid_probabilities]-expected[...,:valid_probabilities]).mean()),
            max_absolute=float(np.abs(native[...,:valid_probabilities]-expected[...,:valid_probabilities]).max()),
            differing_threshold_frames=np.flatnonzero((native[...,:valid_probabilities]>=.5)
                != (expected[...,:valid_probabilities]>=.5)).tolist())
        assert report['vad']['relative_rms'] < args.maximum_relative_rms
        print('Native VAD',report['vad'],flush=True)
        del model,inputs,native,expected
        gc.collect()
    report['complete'] = True
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('Native transcript:',report['native_decoder']['text'],flush=True)
    print('Source RMS',report['source_encoder_relative_rms'],'tokens exact',report['tokens_exact'],flush=True)
    assert report['source_encoder_relative_rms'] < args.maximum_relative_rms


if __name__ == '__main__':
    main()
