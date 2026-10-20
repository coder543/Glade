"""Generate a model-free fixture for the original CUDA BF16 spectral head math."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output path")
    sys.path.insert(0, str(args.source))
    import torch
    from ming_tiny.istft import ISTFT

    torch.set_num_threads(2)
    frames = 5
    index = torch.arange(1765 * frames, dtype=torch.float32).reshape(1, 1765, frames)
    # Exact binary fractions span several BF16 rounding boundaries, including
    # phases beyond one turn and log magnitudes above the source's clip point.
    magnitude = ((index * 7).remainder(113) - 96) / 16
    phase = ((index * 13).remainder(293) - 146) / 16
    magnitude[0, 2, 3] = 5.125
    spectrum = torch.cat((magnitude, phase), dim=1).cuda().bfloat16()
    synthesis = ISTFT(3528, 882, 3528, padding="same").cuda().bfloat16()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        log_magnitude, phase = spectrum.chunk(2, dim=1)
        magnitude = torch.exp(log_magnitude).clamp(max=100)
        cosine, sine = torch.cos(phase), torch.sin(phase)
        waveform = synthesis(magnitude * (cosine + 1j * sine))[0]
        assert magnitude.dtype == torch.float32
        assert cosine.dtype == sine.dtype == torch.bfloat16
        assert synthesis.window.square().dtype == torch.float32
        assert waveform.dtype == torch.float32

    def encoded(value):
        raw = value.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()
        return base64.b64encode(raw).decode("ascii")

    result = dict(
        purpose="Synthetic model-free spectral reconstruction; no checkpoint weights or user audio.",
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        source_sha256=hashlib.sha256((args.source / "ming_tiny/istft.py").read_bytes()).hexdigest(),
        torch=torch.__version__, device="cuda", frames=frames, encoding="base64 little-endian float32",
        spectrum=encoded(spectrum), window=encoded(synthesis.window), waveform=encoded(waveform))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
