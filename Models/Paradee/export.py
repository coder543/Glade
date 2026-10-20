"""Bounded Paradee neural stages with version-specific native waveform reconstruction."""
import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
import reference as v11
import v1_reference as v10

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Kokoro'))
import ane


class Head(nn.Module):
    """Learned 80-Hz head with exact finite-utterance convolution boundaries."""
    def __init__(self, source):
        super().__init__()
        self.input = ane.Conv(source.inp)
        self.norm0, self.norm1 = source.norm0, source.norm1
        self.blocks = source.blocks
        self.depthwise = nn.ModuleList(ane.Conv(block.dw) for block in source.blocks)
        self.output, self.burst = source.out, source.out_b

    @staticmethod
    def normalize(x, layer):
        return F.layer_norm(x.transpose(1, 3), (160,), layer.weight, layer.bias, layer.eps).transpose(1, 3)

    @staticmethod
    def linear(x, layer):
        return F.conv2d(x, layer.weight[:, :, None, None], layer.bias)

    def forward(self, latent, valid):
        x = self.normalize(self.input(latent), self.norm0)*valid
        for block, depthwise in zip(self.blocks, self.depthwise):
            residual = self.normalize(depthwise(x), block.norm)
            residual = self.linear(F.gelu(self.linear(residual, block.pw1)), block.pw2)
            x = (x+residual*block.gamma[None, :, None, None])*valid
        hidden = self.normalize(x, self.norm1)*valid
        return self.linear(hidden, self.output)*valid, self.linear(hidden, self.burst)*valid


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--version', choices=['1.0', '1.1'], default='1.1')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--misaki', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--frames', type=int, default=2048)
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--cpu-fp16-storage', action='store_true')
    for stage in ('text', 'prosody', 'acoustic', 'head', 'vocoder'):
        parser.add_argument('--'+stage+'-device', choices=['ane', 'gpu', 'cpu'], default='ane')
    parser.add_argument('--vocoder-precision', choices=['fp16', 'w8a16'], default='fp16')
    parser.add_argument('--phonemes', default='həlˈO, ðɪs ɪz ɐ tˈɛst ʌv spˈiʧ sˈɪnθəsɪs ˌɔn ði ˈæpᵊl nˈʊɹᵊl ˈɛnʤən.')
    args = parser.parse_args()
    if not 4 <= args.tokens <= 512 or not 16 <= args.frames <= 4096:
        parser.error('Capacities must satisfy 4<=tokens<=512 and 16<=frames<=4096')
    torch.set_num_threads(2); args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.checkpoint/'config.json').read_text())
    if config.get('version') != args.version or config.get('n_token') != 178 or config.get('sample_rate') != 24000:
        raise ValueError('Expected the selected pinned Paradee checkpoint configuration')
    implementation = v10 if args.version == '1.0' else v11
    vocabulary = config['vocab']; model = implementation.load(args.checkpoint, args.source)
    reference = implementation.stages(model, args.phonemes, vocabulary)
    token_count, frame_count = reference['ids'].shape[-1], reference['asr'].shape[-1]
    if token_count > args.tokens or frame_count > args.frames:
        raise ValueError(f'Reference exceeds capacities: {token_count} tokens, {frame_count} frames')
    print('Reference', token_count, 'tokens', frame_count, 'frames', reference['waveform'].numel()/24000, 'seconds', flush=True)
    pad = lambda value, count: F.pad(value, (0, count-value.shape[-1]))
    mask = lambda length, capacity: (torch.arange(capacity)<length).float().reshape(1, 1, 1, capacity)
    ane.FP32_NORMALIZATION = False
    modules = dict(text=ane.Text(model.ts, args.tokens).eval(), prosody=ane.Prosody(model.ts).eval(),
                   acoustic=ane.Acoustic(SimpleNamespace(decoder=model.ds)).eval())
    if args.version == '1.1':
        modules['head'] = Head(model.ds.head).eval()
    else:
        # Preserve the previously qualified generator's FP32 normalization.
        ane.FP32_NORMALIZATION = True
        modules['vocoder'] = ane.Vocoder(SimpleNamespace(decoder=model.ds)).eval()
    ids = pad(reference['ids'], args.tokens)
    inputs = dict(
        text=dict(embeddings=model.ts.bert.embeddings.word_embeddings(ids),
                  text_embedding=model.ts.text_encoder.embedding(ids).transpose(1, 2).unsqueeze(2),
                  valid=pad(torch.ones_like(reference['ids']).float(), args.tokens)),
        prosody=dict(shared=pad(reference['shared'].transpose(1, 2).unsqueeze(2), args.frames),
                     style=model.ts.style, valid=mask(frame_count, args.frames), valid2=mask(frame_count*2, args.frames*2)),
        acoustic=dict(asr=pad(reference['asr'].unsqueeze(2), args.frames),
                      f0=pad(reference['f0'][:, None, None], args.frames*2),
                      noise=pad(reference['noise'][:, None, None], args.frames*2), style=model.ds.style,
                      valid=mask(frame_count, args.frames), valid2=mask(frame_count*2, args.frames*2)),
    )
    names = dict(text=['bert', 'text'], prosody=['f0', 'noise'], acoustic=['latent'])
    expected = dict(text=[reference['bert'][:, :, None], reference['cnn'][:, :, None]],
                    prosody=[reference['f0'][:, None, None], reference['noise'][:, None, None]],
                    acoustic=[reference['latent'][:, :, None]])
    if args.version == '1.1':
        inputs['head'] = dict(latent=pad(reference['latent'].unsqueeze(2), args.frames*2),
                              valid=mask(frame_count*2, args.frames*2))
        names['head'] = ['parameters', 'burst']
        expected['head'] = [reference['parameters'][:, :, None], reference['burst'][:, :, None]]
    else:
        spectrum_capacity = (args.frames*120+32)//32*32
        inputs['vocoder'] = dict(latent=pad(reference['latent'].unsqueeze(2), args.frames*2),
                                 harmonics=pad(reference['harmonics'].unsqueeze(2), spectrum_capacity),
                                 style=model.ds.style, valid20=mask(frame_count*20, args.frames*20),
                                 valid120=mask(frame_count*120+1, spectrum_capacity))
        names['vocoder'] = ['spectrum']
        expected['vocoder'] = [reference['spectrum'][:, :, None]]
    fixture = args.output/'fixture'; fixture.mkdir(exist_ok=True)
    for name, value in reference.items():
        integer = name in ['ids', 'durations']
        value.detach().numpy().astype('<i4' if integer else '<f4').tofile(fixture/(name+('.i32' if integer else '.f32')))
    report = dict(repository=implementation.REPOSITORY, revision=implementation.REVISION,
                  source_revision=implementation.SOURCE_REVISION,
                  phonemes=args.phonemes, tokens=token_count, frames=frame_count,
                  audio_seconds=reference['waveform'].numel()/24000,
                  parameter_audit=model.parameter_audit, stages=[])
    for stage, module in modules.items():
        actual = module(**inputs[stage]); actual = actual if isinstance(actual, tuple) else (actual,)
        errors = [float(torch.linalg.vector_norm(x[..., :y.shape[-1]]-y)/torch.linalg.vector_norm(y))
                  for x, y in zip(actual, expected[stage])]
        if not all(math.isfinite(error) and error < 0.0002 for error in errors):
            raise ValueError(f'{stage} authoring error: {errors}')
        print(stage, 'authoring errors', errors, flush=True)
        module.half(); values = {name: value.detach().half() for name, value in inputs[stage].items()}
        stage_precision = args.vocoder_precision if stage == 'vocoder' else args.precision
        if stage_precision == 'w8a16':
            from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
            config = QuantizerConfig(global_config=ModuleQuantizerConfig.presets.w8(axis=0))
            config.set_module_type(torch.nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
            config.set_module_type(torch.nn.Linear, ModuleQuantizerConfig.presets.w8(axis=0))
            quantizer = Quantizer(module, config); quantizer.prepare(tuple(values.values())).half()
            module = quantizer.finalize().half()
        for name, value in values.items(): value.numpy().tofile(fixture/(stage+'-input-'+name+'.f16'))
        start = time.perf_counter()
        exported = torch.export.export(module, tuple(values.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter().add_exported_program(exported, input_names=list(values), output_names=names[stage])
        program = converter.to_coreai(); program.optimize(); program.save_asset(args.output/(stage+'.aimodel'))
        report['stages'].append(dict(name=stage, precision=stage_precision, export_seconds=time.perf_counter()-start,
                                     relative_rms=errors, inputs={name: list(value.shape) for name, value in values.items()}))
        print('Saved', stage, flush=True); del exported, converter, program; gc.collect()
    implementation.write_cpu(model, args.output, half=args.cpu_fp16_storage)
    metadata = dict(schema_version=2, model_family='paradee', model_version=args.version,
                    repository=implementation.REPOSITORY, revision=implementation.REVISION,
                    source_revision=implementation.SOURCE_REVISION, sample_rate=24000,
                    token_capacity=args.tokens, frame_capacity=args.frames, precision=args.precision,
                    stage_precisions={row['name']: row['precision'] for row in report['stages']},
                    vocoder_fp32_normalization=args.version == '1.0',
                    cpu_storage='float16' if args.cpu_fp16_storage else 'float32',
                    text_width=192, text_style_width=32, decoder_style_width=16, acoustic_channels=128,
                    head=implementation.HEAD_METADATA, vocabulary=vocabulary, model_names=list(modules),
                    learned_parameters=model.parameter_audit['learned_total'],
                    parameter_components=model.parameter_audit['components'],
                    normalization='masked_full_utterance', compute_units={name: {'ane': 'neural_engine', 'gpu': 'gpu', 'cpu': 'cpu'}[getattr(args, name+'_device')] for name in modules})
    spec = importlib.util.spec_from_file_location('misaki_package', Path(__file__).resolve().parents[1]/'Misaki/package.py')
    packaging = importlib.util.module_from_spec(spec); spec.loader.exec_module(packaging)
    metadata['frontend'] = packaging.attach(args.misaki, args.output)
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    shutil.copy2(args.checkpoint/'LICENSE', args.output/'LICENSE')


if __name__ == '__main__': main()
