"""Exact finite Fourier basis for every relative offset of a static window.

The finite table has2*S-1 real samples per learned query coordinate. Its full
real DFT therefore needs S sine/cosine pairs, rather than retaining all512
frequencies of the original1024-dimensional positional encoding. Every table
sample is retained; this is not low-rank truncation or a context restriction.
Floating-point reassociation must still be validated in compiled inference.
"""
import math
import torch
from torch import nn
from layout_attention import LayoutAttention


class FiniteFourierRelative(nn.Module):
    def __init__(self, original_table, capacity, output_weight, sine, cosine):
        super().__init__()
        self.capacity = capacity
        period = 2*capacity-1
        assert original_table.shape == (period, 128)
        # The existing table is ordered by offsets S-1,...,0,...,-(S-1).
        # Reorder it to DFT indices0,...,S-1,-(S-1),...,-1 (modulo the period).
        index = torch.arange(period)
        signed_offset = torch.where(index < capacity, index, index-period)
        table = original_table.detach()[capacity-1-signed_offset].double()
        spectrum = torch.fft.rfft(table, dim=0)/period
        cosine_weight = 2*spectrum.real
        sine_weight = -2*spectrum.imag
        # Odd period: only DC has no distinct negative-frequency partner.
        cosine_weight[0] *= 0.5
        self.project = nn.Conv2d(128, 2*capacity, 1, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat(
            [sine_weight, cosine_weight], 0).float()[:, :, None, None].contiguous())
        self.output = nn.Conv2d(2*capacity, capacity, 1, bias=False, device='meta')
        self.output.weight = output_weight
        self.register_buffer('sin', sine)
        self.register_buffer('cos', cosine)

    def forward(self, q):
        sine_coefficient, cosine_coefficient = self.project(q).chunk(2, 1)
        rotated = torch.cat([
            sine_coefficient*self.sin+cosine_coefficient*self.cos,
            cosine_coefficient*self.sin-sine_coefficient*self.cos], 1)
        return self.output(rotated)


class FourierAttention(LayoutAttention):
    def __init__(self, source, norm, capacity):
        # Obtain exactly the same FP32 projected table as the original gather
        # path, then change its representation. The checkpoint is not modified.
        super().__init__(source, norm, capacity, factor_relative=False)
        del self.indices  # The complete Fourier basis replaces indexed lookup.
        period = 2*capacity-1
        angle = (torch.arange(capacity).double()[:, None]
            *torch.arange(capacity).double()[None, :]*(2*math.pi/period))
        sine = angle.sin().T.float()[None, :, None, :].contiguous()
        cosine = angle.cos().T.float()[None, :, None, :].contiguous()
        output_weight = nn.Parameter(torch.cat(
            [angle.cos(), angle.sin()], 1).float()[:, :, None, None].contiguous())
        self.relative = nn.ModuleList([FiniteFourierRelative(
            head.weight.detach()[:, :, 0, 0], capacity, output_weight, sine, cosine)
            for head in self.relative])
        self.factor_relative = True


def replace_encoder_relative(encoder, source_layers, capacity):
    """Apply to an uncompressed Encoder before full-model FP32 validation."""
    assert len(encoder.blocks) == len(source_layers)
    for block, source in zip(encoder.blocks, source_layers):
        block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
    return encoder
