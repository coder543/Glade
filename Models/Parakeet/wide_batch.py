"""Flatten independent spatial lanes only across positionwise operations."""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Block, Convolution, FeedForward
from layout_attention import LayoutAttention


def wide(x):
    return x.reshape(x.shape[0], x.shape[1], 1, x.shape[2]*x.shape[3])


class WideFeedForward(FeedForward):
    def forward(self, x):
        return super().forward(wide(x)).reshape(x.shape)


class WideConvolution(Convolution):
    def forward(self, x, valid):
        b, c, h, s = x.shape
        a, gate = self.up(self.norm(wide(x))).reshape(b, 2*c, h, s).chunk(2, 1)
        # Restore separate rows before the temporal kernel. No cross-lane halo.
        y = self.depth(a*gate.sigmoid()*valid)
        return self.down(wide(F.silu(y*self.scale+self.bias))).reshape(b, c, h, s)


class WideRelative(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.project, self.output = original.project, original.output
        self.register_buffer('sin', original.sin)
        self.register_buffer('cos', original.cos)

    def forward(self, q):
        b, _, h, s = q.shape
        a, v = self.project(wide(q)).reshape(b, 1024, h, s).chunk(2, 1)
        rotated = torch.cat([a*self.sin+v*self.cos, v*self.sin-a*self.cos], 1)
        return self.output(wide(rotated)).reshape(b, s, h, s)


class WideAttention(LayoutAttention):
    def __init__(self, source, norm, capacity):
        super().__init__(source, norm, capacity, factor_relative=True)
        self.relative = nn.ModuleList([WideRelative(head) for head in self.relative])

    def forward(self, x, valid):
        n = self.norm(wide(x))
        q, k, v = [projection(n).reshape(x.shape) for projection in (self.q, self.k, self.v)]
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            score = torch.matmul(ki.permute(0, 2, 3, 1),
                (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            relative = self.relative[head](qi+self.v_bias[:, part])
            prob = ((score+relative)*(128**-0.5)+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1, 2),
                prob.transpose(1, 2)).transpose(1, 2))
        return self.out(wide(torch.cat(outputs, 1))).reshape(x.shape)


class WideBlock(Block):
    def __init__(self, source, capacity):
        super().__init__(source, capacity)
        self.ff1 = WideFeedForward(source.feed_forward1, source.norm_feed_forward1)
        self.ff2 = WideFeedForward(source.feed_forward2, source.norm_feed_forward2)
        self.conv = WideConvolution(source.conv, source.norm_conv)
        self.attention = WideAttention(source.self_attn, source.norm_self_att, capacity)

    def forward(self, x, valid):
        x = x+0.5*self.ff1(x)
        x = x+self.attention(x, valid)
        x = x+self.conv(x, valid)
        x = x+0.5*self.ff2(x)
        return self.norm(wide(x)).reshape(x.shape)
