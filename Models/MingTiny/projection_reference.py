"""Capture source host-projection and posterior rounding without loading the model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "reference", "decoder-reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new operator-reference directory")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.source))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ming_tiny.modeling_audio_vae import DiagonalGaussianDistribution

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    source_metadata = json.loads((args.reference / "reference.json").read_text())
    for directory in (args.reference, args.decoder_reference):
        metadata = json.loads((directory / "reference.json").read_text())
        assert digest(directory / "reference.safetensors") == metadata["files"]["reference.safetensors"]
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    rows, values = [], {}

    def weight(name):
        with safe_open(str(args.checkpoint / index[name]), framework="pt") as handle:
            return handle.get_tensor(name).cuda()

    def linear(name, x):
        matrix = weight(name + ".weight")
        bias = weight(name + ".bias") if name + ".bias" in index else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = torch.nn.functional.linear(x, matrix, bias)
        rows.append(dict(name=name, input_dtype=str(x.dtype), weight_dtype=str(matrix.dtype),
                         output_dtype=str(y.dtype), input_shape=list(x.shape), output_shape=list(y.shape)))
        values[name + ".input"] = x.cpu().contiguous().clone()
        values[name + ".output"] = y.cpu().contiguous().clone()
        return y

    with torch.inference_mode(), safe_open(str(args.reference / "reference.safetensors"), framework="pt") as handle:
        pcm = handle.get_tensor("voice.encoder.input.0").cuda().reshape(1, -1, 882)
        parameters = handle.get_tensor("voice.encoder.parameters").cuda().transpose(1, 2)
        noise = handle.get_tensor("voice.encoder.posterior_noise").cuda()
        expected = handle.get_tensor("voice.encoder.output.0").cuda().transpose(1, 2)
        hidden = linear("audio.encoder.fc1", pcm)
        hidden = linear("audio.encoder.fc2", hidden)
        linear("audio.encoder.fc3", hidden[:, :3])
        with safe_open(str(args.decoder_reference / "reference.safetensors"), framework="pt") as decoder:
            linear("audio.decoder.fc1", decoder.get_tensor("latents").cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            posterior = DiagonalGaussianDistribution(parameters)
            sample = posterior.mean + posterior.std * noise
        error = float((sample - expected).abs().max())
        if error != 0:
            raise ValueError(f"Posterior control differs from captured source: {error}")
        rows.append(dict(name="posterior", parameters_dtype=str(parameters.dtype),
                         mean_dtype=str(posterior.mean.dtype), scale_dtype=str(posterior.scale.dtype),
                         deviation_dtype=str(posterior.std.dtype), noise_dtype=str(noise.dtype),
                         sample_dtype=str(sample.dtype), sample_max_error=error))
        values["posterior.mean"] = posterior.mean.cpu().contiguous().clone()
        values["posterior.deviation"] = posterior.std.cpu().contiguous().clone()
        values["posterior.sample"] = sample.cpu().contiguous().clone()
    save_file(values, args.output / "reference.safetensors")
    report = {key: source_metadata[key] for key in ("repository", "revision", "source_revision")}
    report.update(
        purpose="Original Torch BF16 autocast operator controls; fc3 uses a representative input, not the original encoder hidden state. Not a performance benchmark.",
        original_reference_sha256=digest(args.reference / "reference.json"),
        decoder_reference_sha256=digest(args.decoder_reference / "reference.json"),
        torch=torch.__version__, rows=rows,
        files={"reference.safetensors": digest(args.output / "reference.safetensors")},
        tensors={name: dict(shape=list(tensor.shape), dtype=str(tensor.dtype)) for name, tensor in values.items()})
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
