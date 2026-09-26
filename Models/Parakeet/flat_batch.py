"""Keep independent chunks contiguous in W across complete encoder blocks.

Pointwise operators never see an H or N lane axis. Attention and temporal
convolution explicitly split each chunk before mixing positions, preserving
the original independent-chunk semantics.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Block, Convolution
from fourier_attention import FourierAttention


class FlatFourierAttention(FourierAttention):
    def __init__(self, source, norm, capacity, lanes):
        super().__init__(source, norm, capacity)
        self.capacity, self.lanes = capacity, lanes
        for relative in self.relative:
            relative.sin = relative.sin.repeat(1, 1, 1, lanes)
            relative.cos = relative.cos.repeat(1, 1, 1, lanes)

    def forward(self, x, valid):
        assert x.shape == (1, 1024, 1, self.capacity*self.lanes)
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        heads = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            # Both learned projection and common Fourier output basis reuse
            # their weights across the full flat width. Periodic rotation
            # restarts at each chunk, matching the independent position bases.
            relatives = self.relative[head](q[:, part]+self.v_bias[:, part])
            outputs = []
            for start in range(0, x.shape[-1], self.capacity):
                interval = slice(start, start+self.capacity)
                qi, ki, vi = q[:, part, :, interval], k[:, part, :, interval], v[:, part, :, interval]
                score = torch.matmul(ki.permute(0, 2, 3, 1),
                    (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
                mask = (1-valid[..., interval].transpose(1, 3))*(-40000)
                relative = relatives[..., interval]
                probabilities = ((score+relative)*(128**-0.5)+mask).softmax(1)
                outputs.append(torch.matmul(vi.transpose(1, 2),
                    probabilities.transpose(1, 2)).transpose(1, 2))
            heads.append(torch.cat(outputs, -1))
        return self.out(torch.cat(heads, 1))


class FlatConvolution(Convolution):
    def __init__(self, source, norm, capacity):
        super().__init__(source, norm)
        self.capacity = capacity

    def forward(self, x, valid):
        a, gate = self.up(self.norm(x)).chunk(2, 1)
        activated = a*gate.sigmoid()*valid
        # Each temporal kernel receives its own padding at both boundaries.
        depth = torch.cat([self.depth(activated[..., start:start+self.capacity])
            for start in range(0, x.shape[-1], self.capacity)], -1)
        return self.down(F.silu(depth*self.scale+self.bias))


class FlatBlock(Block):
    def __init__(self, source, capacity, lanes):
        super().__init__(source, capacity)
        self.attention = FlatFourierAttention(source.self_attn,
            source.norm_self_att, capacity, lanes)
        self.conv = FlatConvolution(source.conv, source.norm_conv, capacity)
