"""Capture an independent FP32 encoder oracle in either authoring environment.

The MLX path calls the publisher's full-model loader. The Torch path calls the
strict NeMo tensor mapper. Neither imports the other's implementation.
"""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['torch', 'mlx'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--features', type=Path, help='MLX-only oracle control: use captured Torch FP32 mel features')
    parser.add_argument('--mode', choices=['verbatim', 'clean'], default='verbatim')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a fresh output')
    if args.features and args.backend != 'mlx':
        parser.error('--features is an MLX-only control')
    pcm, rate = sf.read(args.audio, dtype='float32')
    if rate != 16000 or pcm.ndim != 1:
        parser.error('audio must be mono 16 kHz')
    valid_frames = (len(pcm) // 160 + 7) // 8
    if args.backend == 'mlx':
        import mlx.core as mx
        spec = importlib.util.spec_from_file_location('publisher_fluid_mlx', args.checkpoint / 'fluid_speech_mlx.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.load(str(args.checkpoint), dtype=mx.float32, clean_mode=args.mode == 'clean')
        mel = module.log_mel(mx.array(pcm, dtype=mx.float32), model.preprocessor_config)
        if args.features:
            captured = np.load(args.features)['features']
            if captured.shape != tuple(mel.shape) or captured.dtype != np.float32:
                parser.error('captured features must match the source frontend shape and FP32 dtype')
            mel = mx.array(captured)
        lengths = mx.array([len(pcm) // 160], dtype=mx.int32)
        subsampling, _ = model.encoder.pre_encode(mel, lengths)
        encoded, _ = model.encoder(mel, lengths)
        projected = model.joint.enc(encoded)
        mx.eval(mel, subsampling, projected)
        arrays = {name: np.asarray(value) for name, value in dict(
            features=mel, subsampling=subsampling[:, :valid_frames], encoder=projected[:, :valid_frames]).items()}
        text = model.generate(mel)[0].text
    else:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from Parakeet.reference import load, features, subsample, encode, decode, vocabulary
        from FluidSpeech.source import checkpoint_mode
        torch.set_num_threads(2)
        with torch.inference_mode():
            with checkpoint_mode(args.checkpoint, args.mode) as checkpoint:
                model, frontend = load(checkpoint)
            mel, valid = features(pcm, frontend)
            projected = encode(model, mel, valid)
            arrays = dict(features=mel.numpy(), subsampling=subsample(model, mel, valid)[:, :valid_frames].numpy(),
                          encoder=projected.numpy())
            ids, _ = decode(model, projected)
            text = vocabulary(args.checkpoint).decode(ids)
    np.savez(args.output, **arrays)
    args.output.with_suffix('.json').write_text(json.dumps(dict(
        backend=args.backend, precision='fp32', valid_frames=valid_frames,
        transcriptionStyle=args.mode, audioSha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        frontend='captured Torch features' if args.features else 'backend source frontend',
        fixedFeaturesSha256=hashlib.sha256(args.features.read_bytes()).hexdigest() if args.features else None,
        text=text, shapes={key: list(value.shape) for key, value in arrays.items()}), indent=2) + '\n')


if __name__ == '__main__':
    main()
