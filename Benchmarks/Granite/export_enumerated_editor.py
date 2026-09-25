"""Export all fused editor layers with static functions sharing one weight payload.

Only padding changes. Common encoder/projector/head assets are linked from the
validated base; every shape retains the complete bidirectional context.
"""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch import nn
from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table
from common import load_editor_layers
from export_fused_editor import FusedEditor


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positions', type=int, nargs='+', default=[288, 704, 832, 928, 1024])
    args = parser.parse_args()
    sizes = args.positions
    if sizes != sorted(set(sizes)) or any(s < 32 or s > 1024 or s % 32 for s in sizes):
        parser.error('positions must be increasing multiples of 32 within 32...1024')
    metadata = json.loads((args.base/'metadata.json').read_text())
    if not metadata.get('fused_editor_only') or metadata['weight_precision'] != 'int8':
        parser.error('requires a validated W8A16 fused-only base')
    metadata.update(editor_positions=sizes[-1], query_tile=sizes[-1], key_tile=sizes[-1],
                    editor_position_buckets=sizes)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output/'metadata.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        parser.error('output contains different metadata; choose a new directory')
    metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
    common = [f'encoder_{i}.aimodel' for i in range(16)] + [
        'ctc_head.aimodel', 'projector.aimodel', 'editor_head.aimodel', 'embeddings.f16', 'tokenizer.json']
    for name in common:
        if not (args.output/name).exists():
            (args.output/name).symlink_to((args.base/name).resolve())
    torch.set_num_threads(2)
    position = torch.export.Dim('positions', min=32, max=1024)
    size = sizes[0]
    inputs = dict(hidden=torch.zeros(1, 2048, 1, size, dtype=torch.float16),
                  cos=torch.ones(1, 128, 1, size, dtype=torch.float16),
                  sin=torch.zeros(1, 128, 1, size, dtype=torch.float16),
                  mask=torch.zeros(1, size, 1, 1, dtype=torch.float16))
    dynamic = {name: {1 if name == 'mask' else 3: position} for name in inputs}
    configs = {f'positions_{s}': {'hidden': (1, 2048, 1, s), 'cos': (1, 128, 1, s),
                                'sin': (1, 128, 1, s), 'mask': (1, s, 1, 1)} for s in sizes}
    for layer in range(40):
        asset = args.output/f'editor_{layer}.aimodel'
        if asset.exists():
            print('Reusing', asset.name, flush=True)
            continue
        sources, _ = load_editor_layers(args.checkpoint, layer, layer + 1)
        module = FusedEditor(sources).eval()
        config = QuantizerConfig(global_config=None)
        config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
        quantizer = Quantizer(module.float(), config)
        quantizer.prepare(tuple(t.float() for t in inputs.values()), dynamic_shapes=dynamic).half()
        module = quantizer.finalize().half()
        ep = torch.export.export(module, tuple(inputs.values()), dynamic_shapes=dynamic).run_decompositions(get_decomp_table())
        program = TorchConverter().add_exported_program(ep, input_names=list(inputs), output_names=['output']).to_coreai()
        program.set_static_shape_config('main', configs)
        program.optimize()
        program.save_asset(asset)
        print('Saved', asset.name, 'bytes', sum(p.stat().st_size for p in asset.rglob('*') if p.is_file()), flush=True)
        del sources, module, quantizer, ep, program
        gc.collect()


if __name__ == '__main__':
    main()
