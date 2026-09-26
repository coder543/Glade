"""Experimental, reproducible cuts at quiet points; never drops any samples.

This is an evaluation policy, not a production VAD or proof that every cut
falls between words. All boundaries are retained for listening/review.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--minimum", type=float, default=90)
    p.add_argument("--maximum", type=float, default=120)
    args = p.parse_args()
    pcm, rate = sf.read(args.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1
    assert 1 <= args.minimum < args.maximum
    step = 320
    power = np.square(pcm[:len(pcm)//step*step].reshape(-1, step)).mean(1)
    # Mean power in a 400-ms window centered on each candidate cut.
    quiet = np.convolve(power, np.ones(20) / 20, mode="same")
    start = 0
    segments = []
    while start < len(pcm):
        if len(pcm) - start <= args.maximum * rate:
            end = len(pcm)
            rms = None
        else:
            low = int((start + args.minimum * rate) / step)
            high = int((start + args.maximum * rate) / step)
            position = low + int(np.argmin(quiet[low:high + 1]))
            end = position * step
            rms = float(np.sqrt(quiet[position]))
        segments.append(dict(start_sample=start, end_sample=end, start_seconds=start/rate,
                             end_seconds=end/rate, boundary_400ms_rms=rms))
        start = end
    save_json(args.output, dict(audio=str(args.audio.resolve()), sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        sample_rate=rate, samples=len(pcm), segments=segments,
        policy=f"Minimum-energy 400-ms window between {args.minimum:g} and {args.maximum:g} seconds after the previous cut; all samples retained",
        note="Experimental context policy. Boundaries and resulting accuracy require review before production use."))
    print([(s["start_seconds"], s["end_seconds"], s["boundary_400ms_rms"]) for s in segments])


if __name__ == "__main__":
    main()
