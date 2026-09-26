"""Controlled editor-padding experiment; common encoder, heads and weights.

Separate scratch assets deliberately trade storage for simple measurements.
They are not a proposed multi-download distribution format.
"""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch
from common import load_editor_layers
from export_fused_editor import FusedEditor
from export_tiled import compress
from export_utils import export


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reference-inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--capacities', type=int, nargs='+', required=True)
    p.add_argument('--layers', type=int, choices=[1, 40], default=1)
    args = p.parse_args()
    torch.set_num_threads(2)
    specs = json.loads(args.reference_inputs.read_text())
    original = {name: np.fromfile(args.reference_inputs.parent/spec['path'], dtype=np.float16).reshape(spec['shape']) for name, spec in specs.items()}
    actual = int((original['mask'] == 0).sum())
    assert all(actual <= s <= 4096 and s % 32 == 0 for s in args.capacities)
    metadata = json.loads((args.base/'metadata.json').read_text())
    for s in args.capacities:
        root = args.output/str(s)
        root.mkdir(parents=True, exist_ok=True)
        m = dict(metadata, query_tile=s, key_tile=s, editor_positions=s, fused_editor=True, fused_editor_only=True, split_editor_assets=False)
        m.pop('experimental_duplicate_editor_weights', None)
        (root/'metadata.json').write_text(json.dumps(m, indent=2)+'\n')
        common = [f'encoder_{i}.aimodel' for i in range(16)] + ['ctc_head.aimodel','projector.aimodel','editor_head.aimodel','embeddings.f16','tokenizer.json']
        for name in common:
            if not (root/name).exists(): (root/name).symlink_to((args.base/name).resolve())
    for layer in range(args.layers):
        if all((args.output/str(s)/f'editor_{layer}.aimodel').exists() for s in args.capacities): continue
        sources, _ = load_editor_layers(args.checkpoint, layer, layer + 1)
        for s in args.capacities:
            root = args.output/str(s)
            asset = root/f'editor_{layer}.aimodel'
            if asset.exists(): continue
            tensors = {}
            for name, value in original.items():
                if name == 'mask':
                    tensor = torch.zeros(1, s, 1, 1, dtype=torch.float16)
                    tensor[:, actual:] = -40000
                else:
                    tensor = torch.zeros(1, value.shape[1], 1, s, dtype=torch.float16)
                    tensor[..., :actual] = torch.from_numpy(value[..., :actual].copy())
                tensors[name] = tensor
            model = FusedEditor(sources)
            if layer == 0:
                expected = model.float()(*[t.float() for t in tensors.values()]).numpy()
                expected.astype(np.float32).tofile(root/'expected.f32')
                inputs = {}
                for name, tensor in tensors.items():
                    tensor.numpy().tofile(root/f'{name}.f16')
                    inputs[name] = dict(path=f'{name}.f16', shape=list(tensor.shape))
                flops = 2*s*(2.5*2048**2+3*2048*4096)+4*s*s*2048
                manifest = dict(asset=str(asset.resolve()), inputs=inputs, expected='expected.f32',
                                active_positions=actual, output_shape=list(expected.shape), flops=flops)
                (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            export(compress(model, tensors, 'w8a16'), tensors, asset)
            del model, tensors
            gc.collect()
        del sources
        gc.collect()


if __name__ == '__main__':
    main()
