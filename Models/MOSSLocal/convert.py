"""Bounded offline conversion of Local Transformer v1.5 to mapped Swift MLX weights.

Read one tensor at a time; never instantiate the original 4.55B model on the Mac.
The tied audio embeddings/heads and one-layer local decoder retain FP16 weights.
"""
import argparse
import json
import mmap
from pathlib import Path
import struct
import shutil

import mlx.core as mx
import numpy as np


class Source:
    def __init__(self, path):
        self.file = path.open('rb')
        self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        size = struct.unpack('<Q', self.mapping[:8])[0]
        self.header = json.loads(self.mapping[8:8+size])
        self.start = 8+size

    def read(self, name):
        row = self.header[name]
        first, last = row['data_offsets']
        if row['dtype'] == 'BF16':
            data = np.frombuffer(self.mapping, dtype='<u2', count=(last-first)//2,
                                 offset=self.start+first)
            value = (data.astype(np.uint32) << 16).view(np.float32)
        else:
            value = np.frombuffer(self.mapping, dtype={'F32':'<f4','F16':'<f2'}[row['dtype']],
                                  count=np.prod(row['shape']), offset=self.start+first).astype(np.float32)
        return value.reshape(row['shape'])


class Writer:
    def __init__(self, path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = (path/'weights.bin').open('xb')
        self.tensors, self.linears = {}, {}

    def array(self, name, value):
        mx.eval(value)
        array = np.asarray(value)
        offset = self.file.tell()
        self.file.write(array.tobytes())
        size = array.nbytes
        self.file.write(bytes((-size) % 16384))
        self.tensors[name] = dict(offset=offset, bytes=size, shape=list(array.shape), dtype=str(array.dtype))

    def dense(self, name, value):
        self.array(name, mx.array(value, dtype=mx.float16))

    def linear(self, name, value, scale=1):
        w, scales, biases = mx.quantize(mx.array(value, dtype=mx.float16), group_size=64, bits=4)
        self.array(name+'.weight', w)
        self.array(name+'.scales', scales*scale)
        self.array(name+'.biases', biases*scale)
        self.linears[name] = 4
        mx.clear_cache()

    def finish(self):
        self.file.close()
        (self.path/'mapped-weights.json').write_text(json.dumps(dict(schemaVersion=1,
            modelFamily='moss_tts_local_v1_5', alignment=16384, file='weights.bin', residualScale=8,
            linears=self.linears, tensors=self.tensors), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.checkpoint/'config.json').read_text())
    assert config['model_type'] == 'moss_tts_local' and config['n_vq'] == 12
    mx.set_cache_limit(64*1024**2)
    source = Source(args.checkpoint/'model.safetensors')
    writer = Writer(args.output)
    writer.linear('embedding', source.read('transformer.embed_tokens.weight'))
    writer.dense('finalNorm', source.read('transformer.norm.weight'))
    for i in range(config['qwen3_config']['num_hidden_layers']):
        p, out = f'transformer.layers.{i}.', f'layer.{i}.'
        writer.linear(out+'qkv', np.concatenate([source.read(p+'self_attn.'+x+'_proj.weight') for x in ['q','k','v']]))
        writer.linear(out+'out', source.read(p+'self_attn.o_proj.weight'), 1/8)
        writer.linear(out+'gateUp', np.concatenate([source.read(p+'mlp.'+x+'_proj.weight') for x in ['gate','up']]))
        writer.linear(out+'down', source.read(p+'mlp.down_proj.weight'), 32)
        for dst, src in [('norm1','input_layernorm'),('norm2','post_attention_layernorm'),
                         ('qNorm','self_attn.q_norm'),('kNorm','self_attn.k_norm')]:
            writer.dense(out+dst, source.read(p+src+'.weight'))
        print('Global layer', i, flush=True)
    for name, row in source.header.items():
        if name.startswith('local_transformer.') or name.startswith('audio_embeddings.') or name == 'local_text_lm_head.weight':
            writer.dense(name, source.read(name))
    writer.finish()
    for name in ['config.json','tokenizer.json']:
        shutil.copy2(args.checkpoint/name, args.output/name)
    (args.output/'provenance.json').write_text(json.dumps(dict(repository='OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5',
        revision='be7766a6735b98bd793f7c79fb720b4d0f5d13b8', global_bits=4,
        local_precision='float16', audio_embeddings_and_tied_heads='float16'), indent=2)+'\n')


if __name__ == '__main__':
    main()
