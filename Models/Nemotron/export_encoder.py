"""Qualify the stateful encoder against pinned Transformers before conversion.

This is an encoder experiment, not a complete speech runtime or a release.
Subsampling inputs are captured from the independent streaming reference.
"""
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from checkpoint import load, prompt_inputs
from coreai_torch import TorchConverter, get_decomp_table
from encoder import Encoder, compress


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--fused-qkv', action='store_true', help='Qualify one combined Q/K/V projection per layer')
    p.add_argument('--language', default='auto')
    p.add_argument('--encoder-only', action='store_true', help='Diagnose raw encoder output before language/output projections')
    p.add_argument('--cache-history', type=int, help='Larger physical cache; extra old positions stay masked')
    p.add_argument('--fp16-projector', action='store_true', help='Keep the small language/output projections in FP16')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, processor, repository, revision = load(a.checkpoint)
    assert all(torch.isfinite(v).all() for v in model.parameters()), 'Nonfinite checkpoint'
    source_prompt, graph_prompt = prompt_inputs(model, processor, a.language)
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    features = processor(pcm, sampling_rate=sr, return_tensors='pt').input_features
    valid_history = model.encoder.config.sliding_window-1
    history = a.cache_history or valid_history
    assert history >= valid_history and valid_history in (56,70) and model.encoder.config.num_hidden_layers == 24
    module = Encoder(model, fused_qkv=a.fused_qkv, cache_history=history).eval()
    if a.encoder_only:
        module.has_prompt = False
        module.project = torch.nn.Identity()
        graph_prompt = ()
    keys = torch.zeros(24, 1024, 1, history); values = torch.zeros_like(keys)
    convolutions = torch.zeros(24, 1024, 1, 8)
    oracle_keys = oracle_padding = None
    captured = []
    hook = model.encoder.layers[0].register_forward_pre_hook(lambda m, args: captured.append(args[0].detach().clone()))
    records = []; first = 0
    for step in range(a.steps):
        count = 105 if step == 0 else 112
        assert first+count <= features.shape[1]
        output = model.get_audio_features(input_features=features[:, first:first+count], use_cache=True,
            past_key_values=oracle_keys, padding_cache=oracle_padding, num_lookahead_tokens=13, **source_prompt)
        oracle_keys, oracle_padding = output.past_key_values, output.padding_cache
        hidden = captured.pop().transpose(1, 2).unsqueeze(2).contiguous()
        assert torch.isfinite(hidden).all(), 'Nonfinite reference subsampling'
        assert torch.isfinite(output.last_hidden_state).all(), 'Nonfinite reference encoder'
        assert hidden.shape == (1, 1024, 1, 14)
        mask = torch.zeros(1, history+14, 1, 1)
        mask[:, :history-min(valid_history,step*14)] = -40000
        inputs = (hidden, keys, values, convolutions, mask, *graph_prompt)
        actual, keys, values, convolutions = module(*inputs)
        expected = (output.last_hidden_state if a.encoder_only else output.pooler_output).transpose(1, 2).unsqueeze(2)
        relative = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        print('FP32 streaming step', step, 'relative RMS', relative, flush=True)
        assert relative < 1e-4, (step, relative)
        hidden.half().numpy().tofile(a.output/f'hidden-{step}.f16')
        expected.float().numpy().tofile(a.output/f'expected-{step}.f32')
        records.append(dict(input=f'hidden-{step}.f16', expected=f'expected-{step}.f32',
                            history=min(valid_history, step*14), authoring_relative_rms=relative))
        first += count
    hook.remove()
    manifest = dict(format='nemotron-streaming-encoder-probe-v1',
        repository=repository, revision=revision, language=a.language,
        prompt_id=int(source_prompt['prompt_ids'][0]) if graph_prompt else None,
        chunk_milliseconds=1120, query_positions=14, history_positions=history,
        layers=24, channels=1024, output_channels=1024 if a.encoder_only else 640, steps=records)
    manifest['fused_qkv'] = a.fused_qkv
    manifest['fp16_projector'] = a.fp16_projector
    (a.output/'probe.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if a.validate_only:
        return
    del output, expected, model, processor, oracle_keys, oracle_padding
    gc.collect()
    # Export with fixed-size explicit cache inputs/outputs. Runtime carries these
    # NDArrays between calls rather than copying state through Swift arrays.
    names = ['hidden', 'keys', 'values', 'convolutions', 'mask']
    if graph_prompt: names.append('prompt')
    inputs = tuple(v.float() for v in inputs)
    module = compress(module, inputs, fp16_projector=a.fp16_projector)
    inputs = tuple(v.half() for v in inputs)
    start = time.perf_counter()
    ep = torch.export.export(module, inputs).run_decompositions(get_decomp_table())
    converter = TorchConverter()
    converter.add_exported_program(ep, input_names=names,
        output_names=['encoded', 'next_keys', 'next_values', 'next_convolutions'])
    program = converter.to_coreai(); program.optimize()
    program.save_asset(a.output/'encoder.aimodel')
    print('Saved encoder; authoring seconds', time.perf_counter()-start, flush=True)


if __name__ == '__main__':
    main()
