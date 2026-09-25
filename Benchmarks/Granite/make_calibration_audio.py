"""Create nonoverlapping calibration clips, separate from the evaluation opening."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offsets", type=float, nargs="+", default=[60, 180, 420])
    parser.add_argument("--seconds", type=float, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    info = sf.info(args.source)
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError("Expected mono 16 kHz source")
    clips = []
    for start in args.offsets:
        if start < 24 or start + args.seconds > info.duration:
            raise ValueError("Calibration must exclude the evaluation opening and fit the recording")
        samples, _ = sf.read(args.source, start=round(start * 16000),
                             frames=round(args.seconds * 16000), dtype="float32")
        path = args.output / f"calibration-{start:g}s.wav"
        sf.write(path, samples, 16000, subtype="FLOAT")
        clips.append(dict(path=str(path), start_seconds=start, seconds=args.seconds,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(path)
    manifest = dict(source=str(args.source),
                    source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(), clips=clips)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
