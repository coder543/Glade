"""Persistent HxW layout for one complete, unmodified attention sequence.

H is a spatial subdivision of one chunk, never an independent attention lane.
Pointwise projections and normalization keep this layout across blocks. Only
attention mixing and temporal depthwise convolution see the flattened sequence.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Block, Convolution
from fourier_attention import FourierAttention


class GridFourierAttention(FourierAttention):
    def __init__(self, source, norm, capacity, height):
        super().__init__(source, norm, capacity)
        assert capacity % height == 0
        self.capacity, self.height, self.width = capacity, height, capacity//height
        for relative in self.relative:
            # Continue positions across rows rather than restarting each row.
            relative.sin = relative.sin.reshape(1, capacity, height, self.width)
            relative.cos = relative.cos.reshape(1, capacity, height, self.width)

    def forward(self, x, valid):
        assert x.shape == (1, 1024, self.height, self.width)
        normalized = self.norm(x)
        q, k, v = self.q(normalized), self.k(normalized), self.v(normalized)
        mask = (1-valid.reshape(1, 1, 1, self.capacity).transpose(1, 3))*(-40000)
        outputs = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            # Both relative-position convolutions keep the grid layout.
            relative = self.relative[head](q[:, part]+self.v_bias[:, part])
            relative = relative.reshape(1, self.capacity, 1, self.capacity)
            qi = (q[:, part]+self.u[:, part]).reshape(1, 128, 1, self.capacity)
            ki = k[:, part].reshape(1, 128, 1, self.capacity)
            vi = v[:, part].reshape(1, 128, 1, self.capacity)
            scores = torch.matmul(ki.permute(0, 2, 3, 1), qi.transpose(1, 2)).transpose(1, 2)
            probabilities = ((scores+relative)*(128**-0.5)+mask).softmax(1)
            mixed = torch.matmul(vi.transpose(1, 2), probabilities.transpose(1, 2)).transpose(1, 2)
            outputs.append(mixed.reshape(1, 128, self.height, self.width))
        return self.out(torch.cat(outputs, 1))


class GridConvolution(Convolution):
    def __init__(self, source, norm, capacity, height):
        super().__init__(source, norm)
        self.capacity, self.height, self.width = capacity, height, capacity//height

    def forward(self, x, valid):
        a, gate = self.up(self.norm(x)).chunk(2, 1)
        activated = (a*gate.sigmoid()*valid).reshape(1, 1024, 1, self.capacity)
        # One full temporal convolution crosses every artificial grid-row
        # boundary, exactly as the original single-chunk convolution does.
        depth = self.depth(activated).reshape(1, 1024, self.height, self.width)
        return self.down(F.silu(depth*self.scale+self.bias))


class GridBlock(Block):
    def __init__(self, source, capacity, height):
        super().__init__(source, capacity)
        self.attention = GridFourierAttention(source.self_attn,
            source.norm_self_att, capacity, height)
        self.conv = GridConvolution(source.conv, source.norm_conv, capacity, height)


class GridChain(nn.Module):
    def __init__(self, sources, capacity, height):
        super().__init__()
        self.blocks = nn.ModuleList([GridBlock(source, capacity, height) for source in sources])

    def forward(self, hidden, valid):
        for block in self.blocks:
            hidden = block(hidden, valid)
        return hidden
