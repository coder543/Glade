"""Experimental shared-weight English streaming entrypoints (80–1,120 ms).

Qualify the requested encoder geometries against NVIDIA/Transformers, including
quality-to-short-context cache handoffs. No changes to the published bundle.
"""
import argparse
import copy
import gc
import json
import shutil
from pathlib import Path
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from checkpoint import load
from encoder import Encoder, compress
from subsampling import Subsampling
from export_decoder import Decoder, JointOnly


def add(converter, module, inputs, name, names, outputs):
    ep = torch.export.export(module, inputs).run_decompositions(get_decomp_table())
    converter.add_exported_program(ep, entrypoint_name=name,
        input_names=names, output_names=outputs)


def save(converter, path):
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(path)
    print('Saved', path, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--component', choices=['encoder', 'subsampling', 'decoder'], required=True)
    p.add_argument('--positions', type=int, nargs='+', choices=[1,2,7,14], default=[14,2])
    a = p.parse_args()
    assert 14 in a.positions and len(a.positions) == len(set(a.positions))
    shapes = [14]+[q for q in a.positions if q != 14]
    def prefix(q): return '' if q == 14 else ('preview_' if q == 2 else f'q{q}_')
    def entry(q): return 'main' if q == 14 else prefix(q)[:-1]
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for name in ['vocabulary.json', 'window.f32', 'mel-filter.f32', 'embeddings.f16', 'LICENSE', 'NOTICE']:
        shutil.copyfile(a.baseline/name, a.output/name)
    metadata = json.loads((a.baseline/'metadata.json').read_text())
    assert metadata['repository'] == 'nvidia/nemotron-speech-streaming-en-0.6b'
    assert not metadata.get('fused_subsampling', False)
    metadata['experimental'] = True
    geometries = [dict(query_positions=q, chunk_milliseconds=80*q,
        first_mel_frames=8*q-7, subsequent_mel_frames=8*q,
        encoder_function=entry(q), first_function=prefix(q)+'first',
        subsequent_function=prefix(q)+'subsequent', decoder_step_function=prefix(q)+'step',
        decoder_joint_function=prefix(q)+'joint') for q in shapes]
    metadata.pop('preview', None)
    if 2 in shapes: metadata['preview'] = next(g for g in geometries if g['query_positions'] == 2)
    metadata['experimental_geometries'] = geometries
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')

    if a.component == 'decoder':
        from safetensors import safe_open
        with safe_open(a.checkpoint/'model.safetensors', framework='pt') as f:
            weights = {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(('decoder.', 'joint.'))}
        module = Decoder(weights).eval().half()
        converter = TorchConverter()
        for q in shapes:
            function_prefix = prefix(q)
            inputs = tuple(torch.zeros(s).half() for s in
                [(1,640,1,1), (1,1280,1,1), (1,1280,1,1), (1,640,1,q)])
            add(converter, module, inputs, function_prefix+'step', ['embedding','hidden','cell','encoder'],
                ['hidden','cell','prediction','token'])
            add(converter, JointOnly(module.joint), (inputs[0],inputs[-1]), function_prefix+'joint',
                ['prediction','encoder'], ['token'])
        save(converter, a.output/'decoder.aimodel')
        return

    model, processor, _, _ = load(a.checkpoint)
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000 and pcm.ndim == 1
    mel = processor(pcm, sampling_rate=sr, return_tensors='pt').input_features
    if a.component == 'subsampling':
        from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import NemotronAsrStreamingEncoderCausalConvPaddingCache
        first = Subsampling(model, True, compact_caches=True).eval()
        steady = copy.copy(first); steady.first = False
        for q in shapes:
            oracle = NemotronAsrStreamingEncoderCausalConvPaddingCache()
            caches = [torch.zeros(s) for s in [(1,1,1,131),(1,256,1,68),(1,256,1,36)]]
            cursor = 0
            for step in range(8):
                frames = 8*q-7 if step == 0 else 8*q
                x = mel[:,cursor:cursor+frames]; cursor += frames
                expected = model.encoder.subsampling(x, padding_cache=oracle)*model.encoder.input_scale
                actual, *caches = (first if step == 0 else steady)(x.transpose(1,2).unsqueeze(1).contiguous(), *caches)
                error = float((actual.squeeze(2).transpose(1,2)-expected).norm()/expected.norm())
                assert error < 1e-5, (q,step,error)
            print('Subsampling parity', q, error, flush=True)
        first.half(); steady.half()
        converter = TorchConverter()
        for q in shapes:
            function_prefix = prefix(q)
            for initial, module in [(True,first),(False,steady)]:
                inputs = tuple(torch.zeros(s).half() for s in
                    [(1,1,128,8*q-7 if initial else 8*q),(1,1,1,131),(1,256,1,68),(1,256,1,36)])
                add(converter,module,inputs,function_prefix+('first' if initial else 'subsequent'),
                    ['mel','cache0','cache1','cache2'],['hidden','next0','next1','next2'])
        save(converter,a.output/'subsampling.aimodel')
        return

    modules = {q: Encoder(model, query=q).eval() for q in shapes}
    records = []
    captured = []
    hook = model.encoder.layers[0].register_forward_pre_hook(lambda m,args: captured.append(args[0].detach()))
    # Also test each shorter query with a populated Q=14 cache. This is how the
    # speculative branch is seeded; the authoritative branch is never mutated.
    schedules = [[q]*max(12, (80+q-1)//q) for q in shapes]
    schedules += [[14]*6+[q]*6 for q in shapes if q != 14]
    for schedule in schedules:
        keys = torch.zeros(24,1024,1,70); values = torch.zeros_like(keys)
        convolutions = torch.zeros(24,1024,1,8)
        oracle_keys = oracle_padding = None
        cursor = positions = 0; errors = []
        for q in schedule:
            frames = q*8-(7 if cursor == 0 else 0)
            output = model.get_audio_features(input_features=mel[:,cursor:cursor+frames], use_cache=True,
                past_key_values=oracle_keys, padding_cache=oracle_padding, num_lookahead_tokens=q-1)
            oracle_keys, oracle_padding = output.past_key_values, output.padding_cache
            hidden = captured.pop().transpose(1,2).unsqueeze(2).contiguous()
            mask = torch.zeros(1,70+q,1,1); mask[:,:70-min(70,positions)] = -40000
            actual,keys,values,convolutions = modules[q](hidden,keys,values,convolutions,mask)
            expected = output.pooler_output.transpose(1,2).unsqueeze(2)
            error = float((actual-expected).norm()/expected.norm())
            assert error < 1e-4, (q,positions,error)
            errors.append(error); cursor += frames; positions += q
        records.append(dict(schedule=schedule, maximum_relative_rms=max(errors)))
        print('Encoder parity', schedule, max(errors), flush=True)
    hook.remove()
    del model, processor, output, expected, oracle_keys, oracle_padding
    gc.collect()
    converter = TorchConverter()
    quality = None
    for q in shapes:
        calibration = (torch.zeros(1,1024,1,q), keys, values, convolutions, torch.zeros(1,70+q,1,1))
        module = compress(modules.pop(q), calibration, fp16_projector=True)
        # Quantization lowers to FX. Share finalized state by identity except
        # relative-position constants, which depend on the query shape.
        if quality is None:
            quality = module
        else:
            shared_bytes = 0
            source_modules = dict(quality.named_modules())
            for registry in ['_parameters', '_buffers']:
                for path, target in module.named_modules():
                    if '.relative.' in path: continue
                    source = source_modules[path]
                    for name, value in getattr(target, registry).items():
                        replacement = getattr(source, registry)[name]
                        assert torch.equal(value, replacement), (path, name)
                        getattr(target, registry)[name] = replacement
                        shared_bytes += replacement.numel()*replacement.element_size()
            print('Shared finalized parameter/buffer bytes', q, shared_bytes, flush=True)
        inputs = tuple(torch.zeros(s).half() for s in
            [(1,1024,1,q),(24,1024,1,70),(24,1024,1,70),(24,1024,1,8),(1,70+q,1,1)])
        print('Exporting', entry(q), flush=True)
        add(converter,module,inputs,entry(q),['hidden','keys','values','convolutions','mask'],
            ['encoded','next_keys','next_values','next_convolutions'])
        del module
        gc.collect()
    save(converter,a.output/'encoder.aimodel')
    (a.output/'preview-qualification.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__ == '__main__': main()
