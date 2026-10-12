"""Compare real upstream v2 codec hidden states with our exported group math.

Run on a sufficiently large host in an isolated environment. The full FP32
codec is loaded only for qualification, never by the Swift audio decoder.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'MOSS'))
from codec_graphs import Group


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--codes', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reuse-stages', action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    codes = load_file(str(a.codes))['codes'][:, :, :16]
    intermediates = load_file(str(a.output / 'first16-stages.safetensors')) if a.reuse_stages else {}
    def remember(name):
        def hook(module, args, result):
            result = result[0] if isinstance(result, tuple) else result
            intermediates[name] = result.detach().cpu().contiguous()
        return hook
    if not a.reuse_stages:
        codec = AutoModel.from_pretrained(a.checkpoint, trust_remote_code=True, dtype=torch.float32).eval()
        codec.set_attention_implementation('sdpa')
        codec.set_compute_dtype('fp32'); codec.set_codec_weight_dtype('fp32')
        for stage in [0, 2, 4, 6, 8, 10]:
            module = codec.decoder[stage]
            module.input_proj.register_forward_hook(remember(f'stage-{stage}-input'))
            for i, layer in enumerate(module.transformer.layers):
                if (i + 1) % 4 == 0:
                    layer.register_forward_hook(remember(f'codec-{stage}-{i//4}'))
        intermediates['waveform'] = codec.decode(codes).audio
        save_file(intermediates, str(a.output / 'first16-stages.safetensors'))
        del codec
    index = json.loads((a.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    state = {}
    for k, shard in index.items():
        if k.startswith('decoder.0.transformer.layers.') and int(k.split('.')[4]) < 4:
            canonical = k.replace('.self_attn.in_proj.weight', '.self_attn.in_projs.0.weight')\
                .replace('.self_attn.out_proj.weight', '.self_attn.out_projs.0.weight')\
                .replace('.ffn.0.weight', '.linear1.weight').replace('.ffn.2.weight', '.linear2.weight')
            with safe_open(str(a.checkpoint / shard), framework='pt') as f:
                state[canonical] = f.get_tensor(k)
    hidden = intermediates['stage-0-input'].transpose(1, 2).unsqueeze(2)
    t, channels, capacity = hidden.shape[-1], hidden.shape[1], 128
    angle = torch.arange(t)[:, None] * torch.exp(torch.arange(32)*(-torch.log(torch.tensor(10000.))*2/64))[None]
    cos, sin = [f(angle).repeat(1, 2).T[None, :, None] for f in [torch.cos, torch.sin]]
    delta = torch.arange(t)[None, :] - torch.arange(t)[:, None]
    mask = torch.cat([torch.full((capacity, t), -40000.), torch.where((delta >= 0) & (delta < 125), 0., -40000.)], 0)[None, :, None]
    inputs = dict(hidden=hidden, cos=cos, sin=sin, mask=mask,
                  keys=torch.zeros(1, channels*4, 1, capacity), values=torch.zeros(1, channels*4, 1, capacity))
    module = Group(state, 0, 0, 4, 20, fold_scales=False).eval()
    native = intermediates['codec-0-0'].transpose(1, 2).unsqueeze(2)
    fp32, _, _ = module(**inputs)
    module.half()
    fp16, _, _ = module(**{k:v.half() for k,v in inputs.items()})
    def rms(x, y):
        return float(((x.float()-y.float()).square().sum()/y.float().square().sum()).sqrt())
    report = dict(group_fp32_vs_native=rms(fp32, native), group_fp16_vs_native=rms(fp16, native))
    save_file({k:v.contiguous() for k,v in {**inputs, 'expected':native, 'expected_fp16':fp16.float()}.items()},
              str(a.output / 'codec-0-0-real.safetensors'))
    (a.output / 'numerics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__': main()
