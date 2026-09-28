"""Isolate the multilingual vocabulary projection for ANE placement experiments."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table


class Joint(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.parts = nn.ModuleList()
        for first in range(0, weight.shape[0], 2048):
            last = min(first+2048, weight.shape[0])
            part = nn.Conv2d(640, last-first, 1)
            part.weight = nn.Parameter(weight[first:last, :, None, None].clone())
            part.bias = nn.Parameter(bias[first:last].clone())
            self.parts.append(part)
        self.register_buffer('local_ids', torch.arange(2048).float()[None, :, None, None])
        self.register_buffer('part_ids', torch.arange(len(self.parts)).float()[None, :, None, None])

    def forward(self, joint):
        scores, ids = [], []
        for part in self.parts:
            logits = part(joint)
            score = logits.amax(1, keepdim=True)
            index = torch.where(logits == score, self.local_ids[:, :logits.shape[1]], 2048.).amin(1, keepdim=True)
            scores.append(score); ids.append(index)
        scores, ids = torch.cat(scores, 1), torch.cat(ids, 1)
        part = torch.where(scores == scores.amax(1, keepdim=True), self.part_ids, 2048.).amin(1, keepdim=True)
        index = torch.where(self.part_ids == part, ids, 2048.).amin(1, keepdim=True)
        # Global 13K token IDs cannot be represented exactly in FP16.
        return torch.cat([part, index], 1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    layout = json.loads((a.bundle/'decoder.json').read_text())
    weights = np.fromfile(a.bundle/'decoder.f32', dtype=np.float32)
    def tensor(name):
        t = layout[name]
        return torch.from_numpy(weights[t['offset']:t['offset']+t['count']].reshape(t['shape']).copy())
    weight, bias = tensor('head'), tensor('head_bias')
    module = Joint(weight, bias).eval()
    torch.manual_seed(314159)
    inputs = torch.randn(1,640,1,14).relu()
    direct = torch.nn.functional.conv2d(inputs,weight[:,:,None,None],bias).argmax(1).flatten()
    parts = module(inputs)
    assert torch.equal(parts[0,0,0]*2048+parts[0,1,0],direct)
    module.half(); inputs = inputs.half()
    inputs.numpy().tofile(a.output/'joint.f16')
    direct.numpy().tofile(a.output/'expected-ids.i64')
    ep = torch.export.export(module,(inputs,)).run_decompositions(get_decomp_table())
    converter = TorchConverter()
    converter.add_exported_program(ep,input_names=['joint'],output_names=['token'])
    program = converter.to_coreai(); program.optimize(); program.save_asset(a.output/'joint.aimodel')
    print('Exported FP16 vocabulary head with exact partition/local token representation',flush=True)


if __name__ == '__main__': main()
