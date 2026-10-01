"""Tiny deterministic public-backend control; no downloaded model weights."""
import argparse
import subprocess
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channels', type=int, default=32)
    parser.add_argument('--positions', type=int, default=256)
    parser.add_argument('--depth', type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert args.channels > 0 and args.positions > 0 and args.depth > 0
    layers = []
    with torch.no_grad():
        for index in range(args.depth):
            layer = torch.nn.Conv2d(args.channels, args.channels, 1).half()
            layer.weight.fill_(1 / args.channels)
            layer.bias.fill_(0.125 if index == args.depth-1 else 0)
            layers.append(layer)
            if index != args.depth-1:
                layers.append(torch.nn.ReLU())
    model = torch.nn.Sequential(*layers).eval()
    example = torch.ones(1, args.channels, 1, args.positions).half()
    assert torch.equal(model(example), torch.full_like(example, 1.125))
    converter = TorchConverter()
    program = torch.export.export(model, (example,)).run_decompositions(get_decomp_table())
    converter.add_exported_program(program, entrypoint_name='main', input_names=['x'], output_names=['y'])
    asset = converter.to_coreai()
    asset.optimize()
    asset.save_asset(args.output / 'conv.aimodel')
    traced = torch.jit.trace(model.float(), example.float())
    coreml = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name='x', shape=example.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name='y', dtype=np.float16)], skip_model_load=True)
    coreml.save(str(args.output / 'conv.mlpackage'))
    legacy = ct.convert(traced, convert_to='neuralnetwork', minimum_deployment_target=ct.target.iOS14,
        inputs=[ct.TensorType(name='x', shape=example.shape, dtype=np.float32)], skip_model_load=True)
    spec = legacy.get_spec()
    ct.utils.rename_feature(spec, spec.description.output[0].name, 'y')
    ct.models.MLModel(spec, skip_model_load=True).save(str(args.output / 'conv-network.mlmodel'))
    for source in ['conv.mlpackage', 'conv-network.mlmodel']:
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(args.output / source),
            str(args.output), '--platform', 'watchos', '--deployment-target', '27.0'], check=True)


if __name__ == '__main__':
    main()
