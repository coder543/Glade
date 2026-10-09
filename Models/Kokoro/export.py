"""Export and qualify Kokoro's parallel stages for the public Core AI runtime."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, stages, voice, phonemize, relative, write_cpu_weights, REPOSITORY, REVISION
from ane import Text, Prosody, Acoustic, Vocoder


def padded(x, size):
    return F.pad(x, (0, size - x.shape[-1]))


def valid(count, capacity):
    return (torch.arange(capacity) < count).float().reshape(1, 1, 1, capacity)


def graph_inputs(reference, frames):
    n = reference['asr'].shape[-1]
    return dict(shared=padded(reference['shared'].transpose(1, 2).unsqueeze(2), frames),
                style=reference['style'][:, 128:], valid=valid(n, frames), valid2=valid(n*2, frames*2))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--misaki',type=Path,required=True,help='Qualified Misaki frontend assets to include in the model')
    p.add_argument('--tokens', type=int, default=512)
    p.add_argument('--frames', type=int, default=1280)
    p.add_argument('--vocoder-batch', type=int, choices=[1, 2, 4, 8], default=1,
                   help='Independent utterance lanes in the waveform generator; front stages remain single-lane')
    p.add_argument('--text', default='Hello, this is a test of speech synthesis on the Apple Neural Engine.')
    p.add_argument('--phonemes-file',type=Path,help='Exact original phonemes for a longer qualification fixture')
    p.add_argument('--only-stage', choices=['text', 'prosody', 'acoustic', 'vocoder'])
    p.add_argument('--fp32-normalization', action='store_true')
    p.add_argument('--frontend-device',choices=['ane','gpu'],default='gpu',
                   help='Prosody/acoustic placement; text remains ANE and vocoder GPU')
    args = p.parse_args()
    torch.set_num_threads(2)
    import ane
    ane.FP32_NORMALIZATION = args.fp32_normalization
    args.output.mkdir(parents=True, exist_ok=True)
    previous_metadata = args.output/'metadata.json'
    if args.only_stage and previous_metadata.exists():
        previous = json.loads(previous_metadata.read_text())
        if previous['token_capacity'] != args.tokens or previous['frame_capacity'] != args.frames:
            raise ValueError('--only-stage cannot change bundle capacities; export a new complete bundle')
    model = load(args.checkpoint)
    phonemes = args.phonemes_file.read_text().strip() if args.phonemes_file else phonemize(args.text,args.misaki)[0]
    style = voice(args.checkpoint, 'af_heart', phonemes)
    reference = stages(model, phonemes, style)
    n, t = reference['asr'].shape[-1], reference['ids'].shape[-1]
    print(f'Reference tokens={t} frames={n} audio={reference["waveform"].numel()/24000:.3f}s', flush=True)
    assert t <= args.tokens and n <= args.frames, (t, n)
    modules = dict(text=Text(model, args.tokens).eval(), prosody=Prosody(model).eval(),
                   acoustic=Acoustic(model).eval())
    # The qualified GPU vocoder retains straightforward FP32 statistics. Its
    # convolutions, conditioning and interfaces still use FP16.
    ane.FP32_NORMALIZATION = True
    modules['vocoder'] = Vocoder(model).eval()
    inputs = {}
    input_ids = padded(reference['ids'], args.tokens)
    inputs['text'] = dict(embeddings=model.bert.embeddings.word_embeddings(input_ids),
        text_embedding=model.text_encoder.embedding(input_ids).transpose(1, 2).unsqueeze(2),
        valid=padded(torch.ones_like(reference['ids']).float(), args.tokens))
    inputs['prosody'] = graph_inputs(reference, args.frames)
    inputs['acoustic'] = dict(asr=padded(reference['asr'].unsqueeze(2), args.frames),
        f0=padded(reference['f0'][:, None, None], args.frames*2),
        noise=padded(reference['noise'][:, None, None], args.frames*2), style=style[:, :128],
        valid=valid(n, args.frames), valid2=valid(n*2, args.frames*2))
    spectrum_capacity = (args.frames*120+32)//32*32
    inputs['vocoder'] = dict(latent=padded(reference['latent'].unsqueeze(2), args.frames*2),
        harmonics=padded(reference['harmonics'].unsqueeze(2), spectrum_capacity), style=style[:, :128],
        valid20=valid(n*20, args.frames*20), valid120=valid(n*120+1, spectrum_capacity))
    names = dict(text=['bert', 'text'], prosody=['f0', 'noise'], acoustic=['latent'], vocoder=['spectrum'])
    outputs = dict(text=[reference['bert'].unsqueeze(2), None],
        prosody=[reference['f0'][:, None, None], reference['noise'][:, None, None]],
        acoustic=[reference['latent'].unsqueeze(2)], vocoder=[reference['spectrum'].unsqueeze(2)])
    # The text CNN is followed by a CPU bidirectional LSTM. Compare before it.
    x = model.text_encoder.embedding(reference['ids']).transpose(1, 2)
    for block in model.text_encoder.cnn: x = block(x)
    outputs['text'][1] = x.unsqueeze(2)
    report = dict(repository=REPOSITORY, revision=REVISION, text=None if args.phonemes_file else args.text, phonemes=phonemes,
        tokens=t, frames=n, audio_seconds=reference['waveform'].numel()/24000, stages=[])
    fixture = args.output / 'fixture'
    fixture.mkdir(exist_ok=True)
    for name, value in reference.items():
        if name in ['ids', 'durations']:
            value.numpy().astype(np.int32).tofile(fixture/(name+'.i32'))
        else: value.float().numpy().tofile(fixture/(name+'.f32'))
    for stage in modules:
        if args.only_stage and args.only_stage != stage: continue
        module, source_inputs = modules[stage], inputs[stage]
        if stage == 'vocoder' and args.vocoder_batch > 1:
            source_inputs = {k: v.repeat(args.vocoder_batch, *([1] * (v.ndim-1))) for k, v in source_inputs.items()}
        actual = module(**source_inputs)
        actual = actual if isinstance(actual, tuple) else (actual,)
        errors = [relative(x[..., :y.shape[-1]], y) for x, y in zip(actual, outputs[stage])]
        print(stage, 'FP32 padding/rewrite error:', errors, flush=True)
        assert max(errors) < .0002, (stage, errors)
        module = module.half()
        source_inputs = {k: v.half() if v.is_floating_point() else v for k, v in source_inputs.items()}
        for name, value in source_inputs.items():
            value.numpy().tofile(fixture/(stage+'-input-'+name+('.f16' if value.is_floating_point() else '.i32')))
        started = time.perf_counter()
        ep = torch.export.export(module, tuple(source_inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter().add_exported_program(ep, input_names=list(source_inputs), output_names=names[stage])
        program = converter.to_coreai(); program.optimize(); program.save_asset(args.output/(stage+'.aimodel'))
        row = dict(name=stage, authoring_relative_rms=errors, export_seconds=time.perf_counter()-started,
                   inputs={k: list(v.shape) for k, v in source_inputs.items()})
        report['stages'].append(row)
        print('Saved',stage,row['export_seconds'],flush=True)
        del ep, converter, program
        gc.collect()
    write_cpu_weights(model, args.output)
    from voices import export as export_voices
    voice_names, voice_languages = export_voices(args.checkpoint/'voices', args.output)
    metadata = dict(schema_version=1, model_family='kokoro', repository=REPOSITORY, revision=REVISION,
        precision='w16a16', sample_rate=24000, token_capacity=args.tokens, frame_capacity=args.frames,
        vocoder_batch_capacity=args.vocoder_batch,
        style_dimension=256, voices=voice_names, voice_languages=voice_languages, vocabulary=model.vocab,
        spectrum_capacity=spectrum_capacity,
        model_names=['text','prosody','acoustic','vocoder'], normalization='masked_full_utterance',
        compute_units=dict(text='neural_engine', prosody='neural_engine' if args.frontend_device=='ane' else 'gpu',
                           acoustic='neural_engine' if args.frontend_device=='ane' else 'gpu', vocoder='gpu'),
        cpu_weights='cpu.f32', cpu_layout='cpu.json')
    spec = importlib.util.spec_from_file_location('misaki_package',Path(__file__).resolve().parents[1]/'Misaki/package.py')
    packaging = importlib.util.module_from_spec(spec); spec.loader.exec_module(packaging)
    metadata['frontend'] = packaging.attach(args.misaki,args.output, list(voice_languages.values()))
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    report_path = args.output/'reference.json'
    if args.only_stage and report_path.exists():
        previous = json.loads(report_path.read_text())
        if all(previous[key] == report[key] for key in ['phonemes', 'tokens', 'frames']):
            rows = {row['name']: row for row in previous['stages'] + report['stages']}
            report['stages'] = [rows[name] for name in modules if name in rows]
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    shutil.copyfile(args.checkpoint/'README.md',args.output/'UPSTREAM-README.md')
    shutil.copyfile(Path(__file__).parent/'UPSTREAM-LICENSE',args.output/'LICENSE')


if __name__ == '__main__': main()
