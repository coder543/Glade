"""Whole-chunk Conformer layers, preserving all windows and convolution context.

The runtime bounds a chunk to the exported width; it must not use these zero-halo
graphs as independent acoustic tiles. Other bundle components remain unchanged.
"""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from common import load_source
from ane import ConformerAttention, attention
from tiled import EncoderTile
from export_tiled import compress
from export_utils import export


class WindowBatchedAttention(ConformerAttention):
    def __init__(self, source, batch):
        super().__init__(source)
        self.window_batch = batch

    def forward(self, x, mask):
        b, d, _, s = x.shape
        c = self.context
        assert b == 1 and s % c == 0
        n = self.norm(x)
        windows = s // c
        def windowed(tensor):
            channels = tensor.shape[1]
            return tensor.reshape(1, channels, windows, c).permute(0, 2, 1, 3).reshape(windows, channels, 1, c)
        q = windowed(self.q(n))
        k, v = windowed(self.kv(n)).chunk(2, dim=1)
        outputs = []
        for left in range(0, windows, self.window_batch):
            right = min(left + self.window_batch, windows)
            heads = []
            for qi, ki, vi in zip(q[left:right].split(self.dim, dim=1), k[left:right].split(self.dim, dim=1), v[left:right].split(self.dim, dim=1)):
                relative = torch.gather(self.relative(qi), 1, self.relative_indices.expand(right - left, -1, -1, -1))
                heads.append(attention(qi, ki, vi, self.scale, mask[left:right], relative * self.scale))
            outputs.append(torch.cat(heads, dim=1))
        y = torch.cat(outputs, dim=0).reshape(1, windows, d, c).permute(0, 2, 1, 3).reshape(1, d, 1, s)
        return self.out(y)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=3200)
    p.add_argument('--layers', type=int, choices=[1, 16], default=1)
    p.add_argument('--attention-window-batch', type=int, choices=[0, 4, 8], default=4,
                   help='0 retains the original attention authoring for diagnostic comparison')
    args = p.parse_args()
    width = args.frames
    if width <= 0 or width > 3200 or width % 200:
        p.error('frames must be a multiple of 200 within 200...3200')
    torch.set_num_threads(2)
    metadata = json.loads((args.base/'metadata.json').read_text())
    if metadata['weight_precision'] != 'int8' or metadata.get('encoder_convolution_output_precision') != 'fp16':
        p.error('requires the validated encoder quantization policy')
    metadata.update(encoder_tile=width, encoder_halo=0)
    if args.attention_window_batch:
        metadata['encoder_attention_window_batch'] = args.attention_window_batch
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output/'metadata.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        p.error('output has different metadata; choose a new directory')
    metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
    for source in args.base.iterdir():
        if source.name.startswith('encoder_') or source.name == 'metadata.json':
            continue
        if source.suffix != '.aimodel' and source.name not in ['embeddings.f16', 'tokenizer.json', 'LICENSE', 'NOTICE']:
            continue
        if not (args.output/source.name).exists():
            (args.output/source.name).symlink_to(source.resolve())
    source, _ = load_source(args.checkpoint, 'encoder')
    for layer in range(args.layers):
        asset = args.output/f'encoder_{layer}.aimodel'
        if asset.exists():
            print('Reusing', asset.name, flush=True)
            continue
        inputs = dict(hidden=torch.zeros(1, 160 if layer == 0 else 1024, 1, width, dtype=torch.float16),
                      mask=torch.zeros(width // 200, 200, 1, 200, dtype=torch.float16),
                      valid=torch.ones(1, 1, 1, width, dtype=torch.float16),
                      importance=torch.zeros(1, 1, 1, width, dtype=torch.float16))
        module = EncoderTile(source, layer, halo=0)
        if args.attention_window_batch:
            module.layer.attn = WindowBatchedAttention(source.layers[layer].attn, args.attention_window_batch)
        if layer == 0:
            pcm, sr = sf.read(args.audio, dtype='float32', frames=width * 320)
            assert sr == 16000 and pcm.ndim == 1 and len(pcm) == width * 320
            extractor = get_class_from_dynamic_module('feature_extraction_granite_speech_nar.GraniteSpeechNarFeatureExtractor', str(args.checkpoint))
            features = extractor()(torch.from_numpy(pcm))['input_features']
            inputs['hidden'] = features.transpose(1, 2).unsqueeze(2).half()
            expected = EncoderTile(source, layer).float()(*[t.float() for t in inputs.values()])
            actual = module.float()(*[t.float() for t in inputs.values()])
            relative = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))
            assert relative < 1e-5, relative
            print('FP32 authoring relative RMS', relative, flush=True)
            expected.numpy().astype(np.float32).tofile(args.output/'expected.f32')
            specs = {}
            for name, tensor in inputs.items():
                tensor.numpy().tofile(args.output/f'{name}.f16')
                specs[name] = dict(path=f'{name}.f16', shape=list(tensor.shape))
            manifest = dict(asset=str(asset.resolve()), inputs=specs, expected='expected.f32', active_positions=width,
                            output_shape=list(expected.shape), flops=0,
                            note='Unquantized FP32 authored layer oracle with FP16-rounded real-speech inputs; FLOPs omitted for this numerical/latency probe.')
            (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            del expected, actual, features
        outputs = ('output', 'aux') if module.mid or module.last else ('output',)
        export(compress(module, inputs, 'w8a16', preserve_conv=('down',)), inputs, asset, outputs=outputs)
        del module, inputs
        gc.collect()


if __name__ == '__main__':
    main()
