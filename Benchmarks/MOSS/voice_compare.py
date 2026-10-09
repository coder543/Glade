"""Compare native reference-voice encoding with the upstream FP32 fixture."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--actual', type=Path, required=True)
    args = parser.parse_args()
    expected = load_file(args.reference / 'latent.safetensors')['latent'].reshape(768, -1)
    actual = np.fromfile(args.actual / 'voice-latent.f32', dtype=np.float32).reshape(768, -1)
    reference_codes = np.fromfile(args.reference / 'codes.i32', dtype=np.int32).reshape(-1, 32)
    actual_codes = np.fromfile(args.actual / 'voice-codes.i32', dtype=np.int32).reshape(-1, 32)
    assert expected.shape == actual.shape
    assert reference_codes.shape == actual_codes.shape
    report = {
        'frames': actual.shape[1],
        'latent_relative_rms': float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
        'latent_maximum_absolute_error': float(np.max(np.abs(actual - expected))),
        'code_agreement': float(np.mean(actual_codes == reference_codes)),
        'code_agreement_by_codebook': np.mean(actual_codes == reference_codes, axis=0).tolist(),
    }
    (args.actual / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
