"""Compare unchanged attention with relative projections combined across windows.

Diagnostic first-layer assets only. Each function uses the same W8A16 weights,
valid speech and FP32 oracle; production exports are unaffected. Keep variants
in separate assets so one ANE compiler failure cannot move every case to GPU.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table

from ane import attention
from common import load_source
from export_tiled import compress
from export_whole_encoder import WindowBatchedAttention
from tiled import EncoderTile


class HoistedRelativeAttention(WindowBatchedAttention):
    def __init__(self, source, batch, packed=False):
        super().__init__(source, batch)
        self.packed = packed

    def forward(self, x, mask):
        b, d, _, s = x.shape
        c = self.context
        assert b == 1 and s % c == 0
        windows = s // c

        def windowed(tensor):
            channels = tensor.shape[1]
            return tensor.reshape(1, channels, windows, c).permute(0, 2, 1, 3).reshape(windows, channels, 1, c)

        n = self.norm(x)
        projected = self.q(n)
        if self.packed:
            heads = d // self.dim
            packed = projected.reshape(1, heads, self.dim, s).permute(0, 2, 1, 3).reshape(1, self.dim, 1, heads*s)
            relative = self.relative(packed).reshape(1, 2*c-1, heads, s).permute(0, 2, 1, 3).reshape(1, heads*(2*c-1), 1, s)
            relatives = windowed(relative).split(2*c-1, dim=1)
        else:
            relatives = [windowed(self.relative(q)) for q in projected.split(self.dim, dim=1)]
        qs = windowed(projected).split(self.dim, dim=1)
        k, v = windowed(self.kv(n)).chunk(2, dim=1)
        ks, vs = k.split(self.dim, dim=1), v.split(self.dim, dim=1)
        outputs = []
        for left in range(0, windows, self.window_batch):
            right = min(left+self.window_batch, windows)
            heads = []
            for q, k, v, relative in zip(qs, ks, vs, relatives):
                relative = torch.gather(relative[left:right], 1, self.relative_indices.expand(right-left, -1, -1, -1))
                heads.append(attention(q[left:right], k[left:right], v[left:right], self.scale,
                                       mask[left:right], relative*self.scale))
            outputs.append(torch.cat(heads, dim=1))
        y = torch.cat(outputs, dim=0).reshape(1, windows, d, c).permute(0, 2, 1, 3).reshape(1, d, 1, s)
        return self.out(y)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'base', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads((args.base/'metadata.json').read_text())
    if (metadata.get('encoder_halo') != 0 or metadata['weight_precision'] != 'int8'
            or metadata.get('encoder_convolution_output_precision') != 'fp16'):
        p.error('requires the validated whole-chunk W8A16 encoder')
    fixture = json.loads((args.base/'manifest.json').read_text())
    inputs = {name: torch.from_numpy(np.fromfile(args.base/spec['path'], dtype=np.float16).reshape(spec['shape']))
              for name, spec in fixture['inputs'].items()}
    args.output.mkdir(parents=True, exist_ok=False)
    specs = {}
    for name, tensor in inputs.items():
        tensor.numpy().tofile(args.output/f'{name}.f16')
        specs[name] = dict(path=f'{name}.f16', shape=list(tensor.shape))
    torch.set_num_threads(2)
    source, _ = load_source(args.checkpoint, 'encoder')
    expected = EncoderTile(source, 0, halo=0).float()(*[v.float() for v in inputs.values()])
    expected.numpy().tofile(args.output/'expected.f32')
    cases = []
    source_bytes = 0
    for name in ['windowed', 'hoisted', 'packed']:
        converter = TorchConverter()
        module = EncoderTile(source, 0, halo=0)
        batch = metadata['encoder_attention_window_batch']
        module.layer.attn = (WindowBatchedAttention(source.layers[0].attn, batch) if name == 'windowed'
                             else HoistedRelativeAttention(source.layers[0].attn, batch, packed=name == 'packed'))
        actual = module.float()(*[v.float() for v in inputs.values()])
        relative = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        assert relative < 1e-5, (name, relative)
        module = compress(module, inputs, 'w8a16', preserve_conv=('down',))
        ep = torch.export.export(module, tuple(inputs.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name=name, input_names=list(inputs), output_names=['output'])
        program = converter.to_coreai()
        program.optimize()
        asset = args.output/f'{name}.aimodel'
        program.save_asset(asset)
        source_bytes += sum(f.stat().st_size for f in asset.rglob('*') if f.is_file())
        cases.append(dict(size=inputs['hidden'].shape[-1], function=name, asset=str(asset.resolve()), inputs=specs,
                          expected='expected.f32', authoring_relative_rms=relative))
        print('Authored', name, 'relative RMS', relative, flush=True)
        del module, ep, actual, converter, program
        gc.collect()
    manifest = dict(asset=cases[0]['asset'], kind='encoder-relative', channels=1024, depth=1,
                    cases=cases, source_bytes=source_bytes)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved', source_bytes, 'bytes', flush=True)


if __name__ == '__main__':
    main()
