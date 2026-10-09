"""Export a small quantized-language fixture for native Swift qualification."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Models/MOSS'))


def main():
    import mlx.core as mx
    import numpy as np
    from mlx_control import load_control
    from optimized_mlx import optimize
    from batched_mlx import prefill
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prompt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    mx.set_memory_limit(8 * 1024 ** 3)
    mx.set_cache_limit(128 * 1024 ** 2)
    model, _ = load_control(args.model, 'rescaled-fp16', with_codec=False)
    heads = optimize(model, 'rescaled-fp16')
    prompt = mx.array(np.load(args.prompt)[0])
    hidden, _ = prefill(model, prompt)
    np.array(hidden.astype(mx.float32)).tofile(args.output)
    print('Saved', hidden.shape, 'quantized reference hidden states', flush=True)


if __name__ == '__main__':
    main()
