"""Capture Tiny's exact resampling, Kaldi fbank and CAMP+ conditioning contract."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import numpy as np
    import torch
    import torchaudio
    from torchaudio.compliance import kaldi
    from ming_tiny.spkemb_extractor import SpkembExtractor

    args.output.mkdir(parents=True, exist_ok=True)
    extractor = SpkembExtractor(str(args.checkpoint / "campplus.onnx"))
    tensors = {}

    def save(name, tensor):
        array = tensor.detach().cpu().float().contiguous().numpy().astype("<f4")
        path = args.output / (name + ".f32")
        path.write_bytes(array.tobytes())
        descriptor = dict(file=path.name, shape=list(array.shape), dtype="float32",
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        tensors[name] = descriptor
        return name

    cases = []
    for rate, channels, count in [(16000, 1, 37921), (44100, 2, 104522),
                                  (48000, 2, 113765)]:
        # Deliberately non-integral frame/end lengths exercise both edge kernels.
        time = torch.arange(count, dtype=torch.float64) / rate
        left = .2 * torch.sin(2 * torch.pi * (183 * time + 41 * time.square()))
        left += .07 * torch.sin(2 * torch.pi * 1273 * time) + .009
        right = .13 * torch.cos(2 * torch.pi * 307 * time) - .017
        source = torch.stack([left] if channels == 1 else [left, right]).float()
        mono = source.mean(dim=0, keepdim=True)
        resampled = (mono if rate == 16000 else
                     torchaudio.transforms.Resample(orig_freq=rate, new_freq=16000)(mono))
        features = kaldi.fbank(resampled, num_mel_bins=80, dither=0,
                               sample_frequency=16000)
        centered = features - features.mean(dim=0, keepdim=True)
        # Invoke the original extractor, including its ONNX session and options.
        embedding = extractor(resampled)
        prefix = str(rate)
        cases.append(dict(
            name=f"deterministic-{rate}-hz-{channels}-channel",
            sample_rate=rate, channels=channels,
            input=save(prefix + "-input", source),
            mono=save(prefix + "-mono", mono),
            resampled=save(prefix + "-resampled", resampled),
            fbank=save(prefix + "-fbank", features),
            centered_fbank=save(prefix + "-centered-fbank", centered),
            embedding=save(prefix + "-embedding", embedding),
        ))
    source_files = ["ming_tiny/spkemb_extractor.py", "ming_tiny/inference.py"]
    model = args.checkpoint / "campplus.onnx"
    report = dict(
        schema_version=1,
        purpose="Numerical reference only; deterministic synthetic signals are not voice-cloning quality evidence.",
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        repository="inclusionAI/Ming-3.0-tts-tiny",
        revision="b170071302cb0b06435ea784787b119f40a08be8",
        source_files={name: hashlib.sha256((args.source / name).read_bytes()).hexdigest()
                      for name in source_files},
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        versions={name: importlib.metadata.version(name)
                  for name in ("torch", "torchaudio", "onnxruntime", "numpy")},
        fbank_signature=str(inspect.signature(kaldi.fbank)),
        resample_signature=str(inspect.signature(torchaudio.transforms.Resample)),
        cases=cases, tensors=tensors,
    )
    (args.output / "speaker-reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([dict(name=row["name"],
                           feature_shape=tensors[row["fbank"]]["shape"]) for row in cases]))


if __name__ == "__main__":
    main()
