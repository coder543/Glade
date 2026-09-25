"""Export whole-chunk encoder functions with shared weights and less padding."""
import argparse
import gc
import json
from pathlib import Path

import torch
from coreai_torch import TorchConverter, get_decomp_table

from common import load_source
from export_tiled import compress
from export_whole_encoder import WindowBatchedAttention
from tiled import EncoderTile


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[1200, 2400, 2800, 3200])
    args = p.parse_args()
    sizes = args.frames
    if sizes != sorted(set(sizes)) or any(s <= 0 or s > 3200 or s % 200 for s in sizes):
        p.error('frames must be increasing multiples of 200 within 200...3200')
    metadata = json.loads((args.base/'metadata.json').read_text())
    if (metadata.get('encoder_halo') != 0 or metadata['weight_precision'] != 'int8'
            or metadata.get('encoder_convolution_output_precision') != 'fp16'):
        p.error('requires the validated whole-chunk W8A16 encoder')
    metadata.update(encoder_tile=sizes[-1], encoder_tile_buckets=sizes)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'metadata.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        p.error('output has different metadata; choose a new directory')
    path.write_text(json.dumps(metadata, indent=2)+'\n')
    for asset in args.base.iterdir():
        if asset.name.startswith('encoder_') or asset.name == 'metadata.json':
            continue
        if asset.suffix != '.aimodel' and asset.name not in ['embeddings.f16', 'tokenizer.json', 'LICENSE', 'NOTICE']:
            continue
        if not (args.output/asset.name).exists():
            (args.output/asset.name).symlink_to(asset.resolve())
    torch.set_num_threads(2)
    source, _ = load_source(args.checkpoint, 'encoder')
    for layer in range(16):
        asset = args.output/f'encoder_{layer}.aimodel'
        if all((asset/name).is_file() for name in ['main.hash', 'main.mlirb', 'metadata.json']):
            print('Reusing', asset.name, flush=True)
            continue
        converter = TorchConverter()
        for width in sizes:
            inputs = dict(hidden=torch.zeros(1, 160 if layer == 0 else 1024, 1, width, dtype=torch.float16),
                          mask=torch.zeros(width//200, 200, 1, 200, dtype=torch.float16),
                          valid=torch.ones(1, 1, 1, width, dtype=torch.float16),
                          importance=torch.zeros(1, 1, 1, width, dtype=torch.float16))
            module = EncoderTile(source, layer, halo=0)
            module.layer.attn = WindowBatchedAttention(source.layers[layer].attn, metadata['encoder_attention_window_batch'])
            outputs = ['output', 'aux'] if module.mid or module.last else ['output']
            module = compress(module, inputs, 'w8a16', preserve_conv=('down',))
            ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep, entrypoint_name=f'frames_{width}', input_names=list(inputs), output_names=outputs)
            del module, ep, inputs
            gc.collect()
        program = converter.to_coreai()
        program.optimize()
        program.save_asset(asset)
        print('Saved', asset.name, 'bytes', sum(f.stat().st_size for f in asset.rglob('*') if f.is_file()), flush=True)
        del converter, program
        gc.collect()


if __name__ == '__main__':
    main()
