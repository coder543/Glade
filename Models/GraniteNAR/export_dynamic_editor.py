"""One real W8A16 fused Granite layer: runtime shapes / enumerated shapes.

Uses the validated padding experiment's tensors and independent FP32 oracle.
This is a diagnostic asset, not a production bundle.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table
from common import load_editor_layers
from export_fused_editor import FusedEditor


def write_exact_case(output, padding_root):
    """Test an unaligned, completely unpadded real-speech length as well."""
    reference = json.loads((padding_root/'288/manifest.json').read_text())
    size = reference['active_positions']
    inputs = {}
    for name, spec in reference['inputs'].items():
        tensor = np.fromfile(padding_root/'288'/spec['path'], dtype=np.float16).reshape(spec['shape'])
        tensor = tensor[:, :size] if name == 'mask' else tensor[..., :size]
        path = f'exact-{name}.f16'
        tensor.tofile(output/path)
        inputs[name] = dict(path=path, shape=list(tensor.shape))
    expected = np.fromfile(padding_root/'288'/reference['expected'], dtype=np.float32).reshape(reference['output_shape'])
    expected[..., :size].tofile(output/'exact-expected.f32')
    manifest = json.loads((output/'granite-dynamic.json').read_text())
    manifest['kind'] = 'granite-dynamic-exact'
    manifest['cases'].insert(0, dict(size=size, expected='exact-expected.f32', inputs=inputs, active_positions=size))
    (output/'granite-exact.json').write_text(json.dumps(manifest, indent=2)+'\n')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--padding-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    sizes = [288, 448, 576, 1024]
    manifest = json.loads((args.padding_root/'288/manifest.json').read_text())
    inputs = {name: torch.from_numpy(np.fromfile(args.padding_root/'288'/spec['path'], dtype=np.float16).reshape(spec['shape']))
              for name, spec in manifest['inputs'].items()}
    positions = torch.export.Dim('positions', min=32, max=1024)
    dynamic = {name: {1 if name == 'mask' else 3: positions} for name in inputs}
    layers, _ = load_editor_layers(args.checkpoint, 0, 1)
    module = FusedEditor(layers).eval()
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer = Quantizer(module.float(), config)
    quantizer.prepare(tuple(t.float() for t in inputs.values()), dynamic_shapes=dynamic).half()
    module = quantizer.finalize().half()
    ep = torch.export.export(module, tuple(inputs.values()), dynamic_shapes=dynamic).run_decompositions(get_decomp_table())
    program = TorchConverter().add_exported_program(ep, input_names=list(inputs), output_names=['output']).to_coreai()
    cases = []
    configs = {}
    for size in sizes:
        m = json.loads((args.padding_root/str(size)/'manifest.json').read_text())
        relative = Path(os.path.relpath(args.padding_root/str(size), args.output))
        cases.append(dict(size=size, expected=str(relative/m['expected']), active_positions=m['active_positions'],
                          inputs={name: dict(path=str(relative/spec['path']), shape=spec['shape']) for name, spec in m['inputs'].items()}))
        configs[f'positions_{size}'] = {name: tuple(spec['shape']) for name, spec in m['inputs'].items()}
    for kind in ['granite-dynamic', 'granite-enumerated-multi']:
        variant = deepcopy(program)
        if kind.endswith('multi'):
            variant.set_static_shape_config('main', configs)
        variant.optimize()
        asset = args.output/f'{kind}.aimodel'
        variant.save_asset(asset)
        report = dict(asset=str(asset.resolve()), kind=kind, channels=2048, depth=1, cases=cases,
                      source_bytes=sum(f.stat().st_size for f in asset.rglob('*') if f.is_file()))
        (args.output/f'{kind}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(kind, report['source_bytes'], flush=True)
    write_exact_case(args.output, args.padding_root)


if __name__ == '__main__':
    main()
