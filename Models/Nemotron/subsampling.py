"""Causal streaming subsampling; first and subsequent updates share weights."""
import torch
from torch import nn
from torch.nn import functional as F
from encoder import linear


def transpose_conv(source):
    target = nn.Conv2d(source.in_channels, source.out_channels,
        tuple(reversed(source.kernel_size)), stride=tuple(reversed(source.stride)),
        groups=source.groups, bias=source.bias is not None, device='meta')
    target.weight = nn.Parameter(source.weight.detach().transpose(2, 3).contiguous())
    if source.bias is not None:
        target.bias = nn.Parameter(source.bias.detach())
    return target


class Subsampling(nn.Module):
    def __init__(self, model, first, compact_caches=False):
        super().__init__()
        self.first = first
        self.compact_caches = compact_caches
        source = model.encoder.subsampling
        self.stem = transpose_conv(source.conv_in)
        self.depths = nn.ModuleList([transpose_conv(layer.depthwise_conv) for layer in source.layers])
        self.points = nn.ModuleList([transpose_conv(layer.pointwise_conv) for layer in source.layers])
        self.project = linear(source.linear)
        self.scale = model.encoder.input_scale

    def forward(self, mel, cache0, cache1, cache2):
        if self.compact_caches:
            cache0 = cache0.reshape(1, 1, 131, 1)
            cache1 = cache1.reshape(1, 256, 68, 1)
            cache2 = cache2.reshape(1, 256, 36, 1)
        # Frequency padding is asymmetric and unlike the offline Parakeet frontend.
        x = F.pad(mel, (0, 0, 2, 1))
        next0 = x[..., -1:]
        x = torch.cat([cache0, x], -1)
        if self.first:
            x = F.pad(x, (1, 0))
        x = self.stem(x).relu()
        caches = [cache1, cache2]; next_caches = []
        for depth, point, cache in zip(self.depths, self.points, caches):
            x = F.pad(x, (0, 0, 2, 1))
            next_caches.append(x[..., -1:])
            x = torch.cat([cache, x], -1)
            if self.first:
                x = F.pad(x, (1, 0))
            x = point(depth(x)).relu()
        x = x.flatten(1, 2).unsqueeze(2)
        if self.compact_caches:
            next0 = next0.reshape(1, 1, 1, 131)
            next_caches = [next_caches[0].reshape(1, 256, 1, 68),
                           next_caches[1].reshape(1, 256, 1, 36)]
        return self.project(x)*self.scale, next0, *next_caches
