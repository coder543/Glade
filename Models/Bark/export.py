"""Bark 3.0 Core AI conversion with exact row palettes and full chunk context."""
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
sys.path.insert(0, str(MODELS/'Parakeet'))
sys.path.insert(0, str(MODELS))
from reference import load, features, encode, decode, vocabulary, identity
from ane import Subsampling
from activation import replace_silu
from Bark.palette import palettize
from Bark.decoder import write_decoder
from Bark.encoder import encoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=768)
    parser.add_argument('--layers-per-stage', type=int, choices=[2, 4, 6, 8], default=4)
    parser.add_argument('--palette-rows', type=int, choices=[2, 8], default=8)
    parser.add_argument('--native-silu', action='store_true',
        help='Precision control: use the fused SiLU instead of the equivalent exp/division form')
    args = parser.parse_args()
    if args.frames < 32 or args.frames > 4096 or args.frames % 32:
        parser.error('frames must be a positive multiple of 32, at most 4096')
    if args.output.exists():
        parser.error('output already exists; choose a new candidate directory')
    torch.set_num_threads(2)
    # Shared authoring exports the identical frontend, scalar subsampler and
    # CPU decoder sidecars. It also verifies the independent FP32 reference.
    subprocess.run([sys.executable, str(MODELS/'Parakeet/export.py'),
        '--checkpoint', str(args.checkpoint), '--output', str(args.output),
        '--audio', str(args.audio), '--frames', str(args.frames),
        '--only-stage', 'subsampling', '--precision', 'fp16'], check=True)
    model, frontend = load(args.checkpoint)
    is_pro = identity(model)[0].endswith('-Pro')
    metadata_path = args.output/'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    boundaries = list(range(0, 25, args.layers_per_stage))
    metadata.update(encoder_stage_boundaries=boundaries,
        precision='fp16' if is_pro else 'lut4a16' if args.palette_rows == 2 else 'lut6a16',
        palette_group_size=None if is_pro else args.palette_rows,
        accurate_silu=not args.native_silu,
        convolution_mask='before_bias_free_glu',
        depthwise_convolution='explicit_nine_taps' if is_pro else 'native',
        decoder_graph_layout='batched-only',
        languages=['en'], leading_silence_samples=4000,
        parameter_count=sum(p.numel() for p in model.parameters()),
        encoder_parameter_count=sum(p.numel() for p in model.encoder.parameters())
            + sum(p.numel() for p in model.encoder_projector.parameters()),
        decoder_defaults=dict(strategy='greedy_tdt', do_sample=False,
            provenance=f'https://huggingface.co/{identity(model)[0]}/blob/{identity(model)[1]}/'
                + ('runtime/transcribe_bark_pro.py' if is_pro else 'bark_loader.py')),
        weight_conversion='BF16 to FP16' if is_pro else 'exact learned encoder row palettes; FP16 arithmetic')
    metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
    maximum = (args.frames * 8 - 1) / 100 - 0.25
    if maximum < 1:
        parser.error('capacity too small after leading silence')
    policy = dict(profile='quality', chunk_policy='quiet', chunk_seconds=min(60, maximum),
        encoder_concurrency=2, decoder='ane', decoder_batch_size=32,
        decoder_reuse_outputs=True, decoder_cache_features=True)
    (args.output/'runtime.json').write_text(json.dumps(policy, indent=2)+'\n')
    pcm, rate = sf.read(args.audio, dtype='float32')
    if rate != 16000 or pcm.ndim != 1:
        parser.error('calibration audio must be mono 16 kHz')
    original_samples = min(len(pcm), int(maximum * 16000))
    pcm = np.concatenate([np.zeros(4000, np.float32), pcm[:original_samples]])
    mel, valid = features(pcm, frontend)
    expected = encode(model, mel, valid)
    ids, times = decode(model, expected)
    capacity = args.frames
    x = torch.zeros(1, 1, 128, capacity * 8)
    x[..., :mel.shape[1]] = mel.transpose(1, 2).unsqueeze(1)
    masks = [((torch.arange(capacity * 8 // divisor) < (int(valid.sum()) + divisor - 1) // divisor)
        .float()[None, None, :, None]) for divisor in [2, 4, 8]]
    hidden = Subsampling(model).eval()(x, *masks)
    mask = (torch.arange(capacity) < expected.shape[1]).float()[None, None, None, :]
    for index, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        module = encoder(model, capacity, start, stop, explicit_depthwise=is_pro)
        if not args.native_silu:
            assert replace_silu(module) == 3 * (stop - start)
        inputs = dict(hidden=hidden, valid=mask)
        hidden = module(**inputs)
        module = module.half() if is_pro else palettize(module, args.palette_rows)
        inputs = {key: value.half() for key, value in inputs.items()}
        ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(ep, entrypoint_name=f'frames_{capacity}',
            input_names=list(inputs), output_names=['hidden'])
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(args.output/f'encoder_{index}.aimodel')
        print(f'Saved encoder {index}: layers {start}..{stop}', flush=True)
        del inputs, module, ep, converter, program
        gc.collect()
    actual = hidden[..., :expected.shape[1]].squeeze(2).transpose(1, 2)
    error = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
    if not torch.isfinite(actual).all() or error >= 1e-4:
        raise ValueError(f'FP32 graph rewrite differs from source: {error}')
    expected.numpy().tofile(args.output/'reference-encoder.f32')
    (args.output/'reference.json').write_text(json.dumps(dict(
        fixture_samples=original_samples, padded_samples=len(pcm), leading_silence_samples=4000,
        encoder_frames=expected.shape[1], authoring_relative_rms=error,
        token_ids=ids, token_frames=times, text=vocabulary(args.checkpoint).decode(ids)), indent=2)+'\n')
    write_decoder(model, args.checkpoint, args.output)
    del model, frontend, hidden, expected, actual
    gc.collect()
    subprocess.run([sys.executable, str(MODELS/'Parakeet/export_decoder.py'),
        '--checkpoint', str(args.checkpoint), '--output', str(args.output/'decoder_batch.aimodel'),
        '--batched', '--batches', '16', '32'], check=True)
    shutil.copyfile(args.checkpoint/'NOTICE', args.output/'NOTICE')
    (args.output/'NOTICE').open('a').write(
        '\nConverted for Glade. Encoder row palettes preserved where published; '
        'arithmetic uses FP16. Leading silence and original audio are retained.\n')
    shutil.copyfile(args.checkpoint/'coreml/LICENSE', args.output/'LICENSE')
    print('Bark bundle exported:', args.output, flush=True)


if __name__ == '__main__':
    main()
