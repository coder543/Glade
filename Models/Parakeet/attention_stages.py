"""Numerically checked partial graphs to localize attention cost.

These expose intermediate tensors, so timings are not additive estimates of
the fully fused graph. They never replace attention in the shipping model.
"""
import torch
from ane import Attention


STAGES = ('qkv', 'relative_raw', 'relative_gather', 'content', 'probability', 'mix', 'output')


class AttentionStages(Attention):
    def __init__(self, source, norm, capacity, stage):
        super().__init__(source, norm, capacity)
        assert stage in STAGES
        self.stage = stage

    def forward(self, x, valid):
        if self.stage == 'output':
            return self.out(x)
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        if self.stage == 'qkv':
            return torch.cat([q, k, v], 1)
        result = []
        mask = (1-valid.transpose(1, 3)) * -40000
        for i in range(8):
            part = slice(i*128, (i+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            relative = self.relative[i](qi+self.v_bias[:, part])
            if self.stage == 'relative_raw':
                result.append(relative)
                continue
            relative = torch.gather(relative, 1, self.indices.expand(x.shape[0], -1, x.shape[2], -1))
            if self.stage == 'relative_gather':
                result.append(relative)
                continue
            score = torch.matmul(ki.permute(0, 2, 3, 1),
                (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            if self.stage == 'content':
                result.append(score)
                continue
            prob = ((score+relative)*(128**-0.5)+mask).softmax(1)
            if self.stage == 'probability':
                result.append(prob)
                continue
            result.append(torch.matmul(vi.transpose(1, 2), prob.transpose(1, 2)).transpose(1, 2))
        return torch.cat(result, 1)
