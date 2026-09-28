"""Qualify one graph per update, sharing weights between first/steady entrypoints."""
import argparse
import gc
import json
import os
from pathlib import Path
import soundfile as sf
import torch
from torch import nn
from transformers import AutoProcessor, NemotronAsrStreamingForRNNT
from coreai_torch import TorchConverter, get_decomp_table
from encoder import Encoder, compress
from subsampling import Subsampling


class StreamingEncoder(nn.Module):
    def __init__(self, model, first):
        super().__init__()
        self.subsampling = Subsampling(model, first, compact_caches=True)
        self.encoder = Encoder(model)

    def forward(self, mel, cache0, cache1, cache2, keys, values, convolutions, mask):
        hidden, next0, next1, next2 = self.subsampling(mel, cache0, cache1, cache2)
        encoded, next_keys, next_values, next_convolutions = self.encoder(hidden, keys, values, convolutions, mask)
        return encoded, next_keys, next_values, next_convolutions, next0, next1, next2


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    model = NemotronAsrStreamingForRNNT.from_pretrained(a.checkpoint,
        dtype=torch.float32, attn_implementation='sdpa').eval()
    processor = AutoProcessor.from_pretrained(a.checkpoint)
    pcm, sr = sf.read(a.audio, dtype='float32'); assert sr == 16000 and pcm.ndim == 1
    features = processor(pcm, sampling_rate=sr, return_tensors='pt').input_features
    first = StreamingEncoder(model, True).eval(); subsequent = StreamingEncoder(model, False).eval()
    caches = [torch.zeros(1, 1, 1, 131), torch.zeros(1, 256, 1, 68), torch.zeros(1, 256, 1, 36)]
    keys = torch.zeros(24, 1024, 1, 70); values = torch.zeros_like(keys)
    convolutions = torch.zeros(24, 1024, 1, 8)
    oracle_keys = oracle_padding = None; cursor = 0; example = {}; checks = []
    for step in range(12):
        count = 105 if step == 0 else 112
        mel = features[:, cursor:cursor+count]
        source = model.encoder(mel, use_cache=True, past_key_values=oracle_keys,
            padding_cache=oracle_padding, num_lookahead_tokens=13)
        oracle_keys, oracle_padding = source.past_key_values, source.padding_cache
        mask = torch.zeros(1, 84, 1, 1); mask[:, :max(0, 70-step*14)] = -40000
        inputs = (mel.transpose(1, 2).unsqueeze(1).contiguous(), *caches, keys, values, convolutions, mask)
        module = first if step == 0 else subsequent
        actual, keys, values, convolutions, *caches = module(*inputs)
        expected = model.encoder_projector(source.last_hidden_state).transpose(1, 2).unsqueeze(2)
        rms = float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
        assert rms < 1e-4, (step, rms)
        print('Fused source update', step, 'relative RMS', rms, flush=True)
        checks.append(rms)
        if step < 2: example[step] = inputs
        cursor += count
    converter = TorchConverter()
    for index, module in enumerate([first, subsequent]):
        inputs = example[index]
        module = compress(module, inputs)
        ep = torch.export.export(module, tuple(x.half() for x in inputs)).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, entrypoint_name='first' if index == 0 else 'subsequent',
            input_names=['mel', 'cache0', 'cache1', 'cache2', 'keys', 'values', 'convolutions', 'mask'],
            output_names=['encoded', 'next_keys', 'next_values', 'next_convolutions', 'next0', 'next1', 'next2'])
        print('Authored fused entrypoint', index, flush=True)
        del module, ep
        gc.collect()
    program = converter.to_coreai(); program.optimize(); program.save_asset(a.output/'encoder.aimodel')
    for name in ['decoder.f32', 'decoder.json', 'vocabulary.json', 'mel-filter.f32', 'window.f32', 'reference.json']:
        os.link(a.base/name, a.output/name)
    metadata = json.loads((a.base/'metadata.json').read_text())
    metadata['fused_subsampling'] = True
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (a.output/'authoring-checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print('Saved fused streaming encoder', flush=True)


if __name__ == '__main__':
    main()
