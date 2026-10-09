"""Materialize the codec's small FP32 boundary tensors for native Swift."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec', type=Path, required=True)
    args = parser.parse_args()
    source = load_file(str(args.codec / 'resources.safetensors'))
    weights = {}
    for name, value in source.items():
        if '.parametrizations.weight.' in name:
            if not name.endswith('original1'):
                continue
            prefix = name.split('.parametrizations.weight.')[0]
            gain = source[prefix + '.parametrizations.weight.original0']
            value = gain * value / np.sqrt(np.sum(value * value, axis=tuple(range(1, value.ndim)), keepdims=True))
            name = prefix + '.weight'
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        weights[name] = np.asarray(value, dtype=np.float32)
    layout, offset = {}, 0
    with (args.codec / 'boundary.f32').open('wb') as output:
        for name, value in weights.items():
            value.tofile(output)
            layout[name] = dict(offset=offset, count=value.size, shape=list(value.shape))
            offset += value.size
    (args.codec / 'boundary.json').write_text(json.dumps(layout, indent=2) + '\n')
    print('Swift boundary resources:', offset * 4, 'bytes')


if __name__ == '__main__':
    main()
