"""Original CAMP+ controls around its 100-frame segment-pooling boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio.compliance.kaldi as kaldi


def main(checkpoint: Path, output: Path):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(checkpoint / "campplus.onnx"), sess_options=options,
        providers=["CPUExecutionProvider"])
    tensors = {}
    cases = []

    def save(name, value):
        data = np.asarray(value, dtype="<f4").tobytes()
        (output / (name + ".f32")).write_bytes(data)
        tensors[name] = dict(
            file=name + ".f32", shape=list(value.shape), dtype="float32",
            sha256=hashlib.sha256(data).hexdigest())
        return name

    for post_stride_frames in (99, 100, 101, 205):
        frames = post_stride_frames * 2
        samples = (frames - 1) * 160 + 400
        time = torch.arange(samples, dtype=torch.float32) / 16000
        waveform = (
            0.2 * torch.sin(2 * torch.pi * 173 * time)
            + 0.11 * torch.sin(2 * torch.pi * 419 * time)
            + 0.06 * torch.sin(2 * torch.pi * 1017 * time)
        ).unsqueeze(0)
        features = kaldi.fbank(
            waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
        assert features.shape == (frames, 80)
        centered = features - features.mean(dim=0, keepdim=True)
        embedding = session.run(None, {"input": centered.unsqueeze(0).numpy()})[0]
        prefix = f"pool-{post_stride_frames}"
        audio_key = save(prefix + "-input", waveform.numpy())
        cases.append(dict(
            name=prefix, sample_rate=16000, channels=1,
            input=audio_key, mono=audio_key, resampled=audio_key,
            fbank=save(prefix + "-fbank", features.numpy()),
            centered_fbank=save(prefix + "-centered-fbank", centered.numpy()),
            embedding=save(prefix + "-embedding", embedding),
            post_stride_frames=post_stride_frames,
        ))
    manifest = dict(
        schema_version=1,
        purpose="Synthetic numerical boundary controls, not voice quality or performance results.",
        model_sha256=hashlib.sha256((checkpoint / "campplus.onnx").read_bytes()).hexdigest(),
        onnxruntime=ort.__version__, graphOptimization="ORT_ENABLE_ALL",
        cases=cases, tensors=tensors)
    (output / "speaker-reference.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.checkpoint, args.output)
