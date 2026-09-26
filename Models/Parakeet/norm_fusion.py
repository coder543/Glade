"""Isolated, algebraically exact LayerNorm scheduling experiments.

Neither variant is a runtime default. The moments identity can lose precision
when the channel mean dominates the standard deviation; compiled accuracy is
an acceptance criterion, not an assumption from FP32 equivalence.
"""
import torch
from torch import nn
from ane import Block, Norm
from fourier_attention import FourierAttention


class AffineNorm(nn.Module):
    """Combine the final broadcast arithmetic into x * scale + offset."""

    def __init__(self, source, moments=False, moment_scale=1):
        super().__init__()
        assert isinstance(source, Norm)
        self.weight = source.weight
        self.bias = source.bias
        self.epsilon = source.epsilon
        self.moments = moments
        assert moment_scale in (1, 16)
        self.moment_scale = moment_scale

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        if self.moments:
            # Exact over the reals. Deliberately do not clamp or approximate
            # the result: instability must fail validation, not be concealed.
            if self.moment_scale == 1:
                variance = x.square().mean(1, keepdim=True)-mean.square()
            else:
                # x² itself can overflow FP16 even when its mean is finite.
                # Scale before squaring, then restore the variance's original
                # units BEFORE adding epsilon. Dividing epsilon by 16² would
                # risk underflow and silently change the normalization.
                small = x*(1/self.moment_scale)
                small_mean = mean*(1/self.moment_scale)
                variance = (small.square().mean(1, keepdim=True)
                    -small_mean.square())*(self.moment_scale*self.moment_scale)
        else:
            variance = (x-mean).square().mean(1, keepdim=True)
        scale = torch.rsqrt(variance+self.epsilon)*self.weight
        offset = self.bias-mean*scale
        return x*scale+offset


def replace_norms(module, variant):
    assert variant in ('baseline', 'affine', 'moments', 'moments-scaled16', 'channels-first')
    if variant == 'baseline':
        return module
    for name, child in list(module.named_children()):
        if isinstance(child, Norm):
            if variant == 'channels-first':
                from channel_norm import ChannelNorm
                setattr(module, name, ChannelNorm(child))
            else:
                setattr(module, name, AffineNorm(child, moments=variant.startswith('moments'),
                    moment_scale=16 if variant == 'moments-scaled16' else 1))
        else:
            replace_norms(child, variant)
    return module


class NormFusionBlock(Block):
    def __init__(self, source, capacity, variant):
        super().__init__(source, capacity)
        self.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
        replace_norms(self, variant)
