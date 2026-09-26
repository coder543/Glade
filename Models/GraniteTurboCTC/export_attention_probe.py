"""Explicit four-block probes with the source model as an independent oracle."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table
from transformers import GraniteSpeech5ForCTC, GraniteSpeech5FeatureExtractor
from ane import Stage, compress


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=3072)
    p.add_argument('--start', type=int, default=2)
    p.add_argument('--stop', type=int, default=6)
    p.add_argument('--window-batches', type=int, nargs='+', default=[1, 2, 4, 8])
    args = p.parse_args()
    assert args.frames % 512 == 0 and 0 <= args.start < args.stop <= 7
    torch.set_num_threads(2)
    model = GraniteSpeech5ForCTC.from_pretrained(args.checkpoint, dtype=torch.float32, attn_implementation='eager').eval()
    extractor = GraniteSpeech5FeatureExtractor.from_pretrained(args.checkpoint)
    with sf.SoundFile(args.audio) as audio:
        assert audio.samplerate == 16000 and audio.channels == 1
        pcm = audio.read(args.frames*320-321, dtype='float32')
    features = extractor(pcm, sampling_rate=16000)['input_features']
    hidden = model.encoder.input_linear(features)
    valid = torch.ones(1, hidden.shape[1], dtype=torch.bool)
    states, lengths = {0: features}, {0: features.shape[1]}
    for i, layer in enumerate(model.encoder.layers[:args.stop]):
        hidden = layer(hidden, attention_mask=valid, position_embeddings=model.encoder.attention_dists)
        if i < 2:
            valid = valid[:, :valid.shape[1]//2*2].reshape(1, -1, 2).all(-1)
        states[i+1], lengths[i+1] = hidden.clone(), hidden.shape[1]
    width = args.frames//2**min(args.start, 2)
    channels = 320 if args.start == 0 else 1024
    x = torch.zeros(1, channels, 1, width)
    x[..., :lengths[args.start]] = states[args.start].transpose(1, 2).unsqueeze(2)
    # The native calibration receives FP16 inputs. Use those same serialized
    # values in the gather control, while separately checking source parity.
    valid = torch.zeros(1, 1, 1, width)
    valid[..., :lengths[args.start]] = 1
    control = Stage(model, args.start, args.stop).eval()
    source = states[args.stop].transpose(1, 2).unsqueeze(2)
    authored = control(x, valid)[..., :lengths[args.stop]]
    source_rms = float(torch.linalg.vector_norm(authored-source)/torch.linalg.vector_norm(source))
    assert source_rms < 1e-4, source_rms
    inputs = dict(hidden=x.half().float(), valid=valid)
    expected = control(**inputs)
    assert torch.isfinite(expected).all()
    variants = [('gather', 4, False), ('gather', 4, True)]
    variants += [('fourier', batch, True) for batch in args.window_batches]
    for mode, batch, preserve_relative in variants:
        root = args.output/f'{mode}-w{batch}-r{16 if preserve_relative else 8}-l{args.start}-{args.stop}-s{args.frames}'
        root.mkdir(parents=True, exist_ok=True)
        module = Stage(model, args.start, args.stop, batch, relative_attention=mode).eval()
        actual = module(**inputs)
        rms = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        assert torch.isfinite(actual).all() and rms < 1e-5, rms
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
        expected.numpy().tofile(root/'expected.f32')
        specifications = {}
        for name, value in inputs.items():
            value.numpy().astype(np.float16).tofile(root/f'{name}.f16')
            specifications[name] = dict(path=f'{name}.f16', shape=list(value.shape))
        module = compress(module, inputs, 'w8a16', preserve_down=True, preserve_relative=preserve_relative)
        ep = torch.export.export(module, tuple(v.half() for v in inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(ep, entrypoint_name='main', input_names=list(inputs), output_names=['output'])
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(root/'model.aimodel')
        manifest = dict(asset=str(root/'model.aimodel'), inputs=specifications,
            expected='expected.f32', output_shape=list(expected.shape), active_positions=lengths[args.stop],
            flops=0, flops_scope='Latency and numerical probe only; no throughput claim.',
            relative_attention=mode, window_batch=batch, preserve_relative=preserve_relative,
            precision='w8a16', source_relative_rms=source_rms, authoring_relative_rms=rms,
            block_indices=list(range(args.start, args.stop)), input_frame_capacity=args.frames,
            relative_representation='Full255-offset finite table, no truncation' if mode == 'fourier' else 'Original learned table and gather')
        (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(root, 'source RMS', source_rms, 'rewrite RMS', rms, flush=True)
        del module, ep, converter, program, actual
        gc.collect()


if __name__ == '__main__':
    main()
