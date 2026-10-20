"""Derive later CPU flow draws without changing the captured source reference."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new derived-control directory')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(2)
    source = json.loads((args.reference / 'reference.json').read_text())
    source_tensors = args.reference / 'reference.safetensors'
    assert sha256(source_tensors) == source['files']['reference.safetensors']
    assert torch.__version__ == source['versions']['torch']
    options = [row['options'] for row in source['calls'] if row['kind'] == 'flow']
    assert len(options) >= 3 and all(row['initial_noise_on_cpu'] is True
                                    and row['noise_dtype'] == 'torch.float32' for row in options)
    observed = [row for row in source['calls'] if row['kind'] == 'random' and row['index'] == 0]
    assert len(observed) >= 3 and all(row['device'] == 'cpu' and row['shape'] == [1, 64, 1]
                                     and row['dtype'] == 'torch.float32' for row in observed)
    generator = torch.Generator(device='cpu').manual_seed(source['seed'])
    tensors = {}
    checks = []
    with safe_open(source_tensors, framework='pt') as saved:
        for step in range(source['latent_shape'][1]):
            key = f'step{step}.flow.noise0'
            value = torch.randn(1, 64, 1, dtype=torch.float32, generator=generator)
            tensors[key] = value
            if key in saved.keys():
                if not torch.equal(value, saved.get_tensor(key)):
                    raise ValueError(f'CPU reconstruction differs from observed {key}')
                checks.append(dict(step=step, bit_exact=True))
        if 'voice.encoder.posterior_noise' in saved.keys():
            tensors['voice.encoder.posterior_noise'] = saved.get_tensor('voice.encoder.posterior_noise')
    assert len(checks) >= 3
    args.output.mkdir(parents=True)
    save_file(tensors, args.output / 'noise.safetensors')
    report = dict(
        purpose='Derived CPU draws, not additional observed source calls. The original reference remains unchanged.',
        source_reference_sha256=sha256(args.reference / 'reference.json'),
        source_tensor_sha256=sha256(source_tensors), torch=torch.__version__, seed=source['seed'],
        schedule='One CPU torch.randn(1,64,1,float32) per emitted latent; voice posterior and zero-temperature SDE draws use the separate CUDA generator.',
        observed_prefix_checks=checks, total_flow_draws=source['latent_shape'][1],
        posterior_noise='Copied exactly from the observed source tensor when present.',
        files={'noise.safetensors': sha256(args.output / 'noise.safetensors')},
        tensors={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in tensors.items()})
    (args.output / 'reference.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(total_flow_draws=report['total_flow_draws'], observed_prefix_checks=checks)))


if __name__ == '__main__':
    main()
