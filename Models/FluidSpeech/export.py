"""Convert the complete Fluid Speech checkpoint, preserving finite-input context."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import soundfile as sf
import torch
from coreai_torch import TorchConverter, get_decomp_table

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS / 'Parakeet'))
sys.path.insert(0, str(MODELS))
from Parakeet.reference import load, features, encode, decode, vocabulary
from Parakeet.ane import Subsampling, compress
from activation import replace_silu
from Bark.encoder import encoder
from FluidSpeech.source import checkpoint_mode


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=384)
    parser.add_argument('--chunk-seconds', type=float, default=30)
    parser.add_argument('--layers-per-stage', type=int, choices=[2, 4, 6], default=4)
    parser.add_argument('--precision', choices=['fp16', 'w8a16'], default='w8a16')
    parser.add_argument('--mode', choices=['verbatim', 'clean'],
                        help='Merge the selected trained mode offline; source files remain unchanged')
    args = parser.parse_args()
    if args.output.exists() or not 32 <= args.frames <= 4096 or args.frames % 32:
        parser.error('choose a fresh output and a frame bucket divisible by 32, up to 4096')
    if not 1 <= args.chunk_seconds <= min(60, (args.frames * 8 - 1) / 100):
        parser.error('chunk duration must fit the frame bucket')
    with checkpoint_mode(args.checkpoint, args.mode) as checkpoint:
        args.checkpoint = checkpoint
        convert(args)


@torch.inference_mode()
def convert(args):
    torch.set_num_threads(2)
    subprocess.run([sys.executable, str(MODELS / 'Parakeet/export.py'),
                    '--checkpoint', str(args.checkpoint), '--output', str(args.output),
                    '--audio', str(args.audio), '--frames', str(args.frames),
                    '--only-stage', 'subsampling', '--precision', args.precision], check=True)
    model, frontend = load(args.checkpoint)
    metadata_path = args.output / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    boundaries = list(range(0, 25, args.layers_per_stage))
    metadata.update(encoder_stage_boundaries=boundaries, accurate_silu=True,
                    convolution_mask='before_bias_free_glu', depthwise_convolution='explicit_nine_taps',
                    decoder_graph_layout='batched-only',
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    frame_cleaner_parameter_count=sum(p.numel() for p in model.encoder.frame_cleaner.parameters()),
                    languages=json.loads((args.checkpoint / 'hub-manifest.json').read_text())['cardData']['language'],
                    decoder_defaults=dict(strategy='greedy_tdt', do_sample=False,
                        provenance=f'https://huggingface.co/{model.source_identity[0]}/blob/{model.source_identity[1]}/README.md'))
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    policy = dict(profile='quality', chunk_policy='quiet', chunk_seconds=args.chunk_seconds,
                  encoder_concurrency=2, decoder='ane', decoder_batch_size=32,
                  decoder_reuse_outputs=True, decoder_cache_features=True)
    (args.output / 'runtime.json').write_text(json.dumps(policy, indent=2) + '\n')
    pcm, rate = sf.read(args.audio, dtype='float32')
    if rate != 16000 or pcm.ndim != 1:
        raise ValueError('calibration audio must be mono 16 kHz')
    pcm = pcm[:(args.frames * 8 - 1) * 160]
    mel, valid = features(pcm, frontend)
    expected = encode(model, mel, valid)
    capacity = args.frames
    padded = torch.zeros(1, 1, 128, capacity * 8)
    padded[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
    masks = [(torch.arange(capacity * 8 // n) < (int(valid.sum()) + n - 1) // n)
             .float()[None, None, :, None] for n in [2, 4, 8]]
    physical = (torch.arange(capacity) < (mel.shape[1] + 7) // 8).float()[None, None, None, :]
    hidden = Subsampling(model).eval()(padded, *masks, physical)
    mask = (torch.arange(capacity) < expected.shape[1]).float()[None, None, None, :]
    for i, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        module = encoder(model, capacity, start, stop, explicit_depthwise=True)
        assert replace_silu(module) == 3 * (stop - start)
        inputs = dict(hidden=hidden, valid=mask)
        hidden = module(**inputs)
        module = compress(module, inputs, args.precision)
        inputs = {key: value.half() for key, value in inputs.items()}
        exported = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(exported, entrypoint_name=f'frames_{capacity}',
                                       input_names=list(inputs), output_names=['hidden'])
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(args.output / f'encoder_{i}.aimodel')
        print(f'Saved encoder {i}: layers {start}..{stop}', flush=True)
        del module, inputs, exported, converter, program
        gc.collect()
    actual = hidden[..., :expected.shape[1]].squeeze(2).transpose(1, 2)
    error = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
    if not torch.isfinite(actual).all() or error >= 1e-4:
        raise ValueError(f'FP32 finite-frame graph rewrite differs from source: {error}')
    ids, times = decode(model, expected)
    (args.output / 'reference.json').write_text(json.dumps(dict(
        fixture_samples=len(pcm), encoder_frames=expected.shape[1], authoring_relative_rms=error,
        token_ids=ids, token_frames=times, text=vocabulary(args.checkpoint).decode(ids)), indent=2) + '\n')
    del model, frontend, expected, actual, hidden
    gc.collect()
    subprocess.run([sys.executable, str(MODELS / 'Parakeet/export_decoder.py'),
                    '--checkpoint', str(args.checkpoint), '--output', str(args.output / 'decoder_batch.aimodel'),
                    '--batched', '--batches', '16', '32'], check=True)
    for name in ['LICENSE', 'NOTICE']:
        shutil.copyfile(args.checkpoint / name, args.output / name)


if __name__ == '__main__':
    main()
