"""Full finite Fourier representation of Granite's learned relative table.

No frequencies or relative offsets are dropped. The original table is ordered
by ascending offsets, unlike Parakeet's descending sinusoidal-derived table.
Only ordinary public Core AI projections and elementwise operations are needed.
"""
import math
import torch
from torch import nn


class FourierRelative(nn.Module):
    def __init__(self, original):
        super().__init__()
        table = original.weight.detach()[:, :, 0, 0].double()
        period, dim = table.shape
        assert period % 2 == 1
        capacity = (period+1)//2
        index = torch.arange(period)
        signed = torch.where(index < capacity, index, index-period)
        spectrum = torch.fft.rfft(table[capacity-1+signed], dim=0)/period
        cosine, sine = 2*spectrum.real, -2*spectrum.imag
        cosine[0] *= 0.5
        self.project = nn.Conv2d(dim, 2*capacity, 1, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat([sine, cosine], 0).float()[:, :, None, None].contiguous())
        angle = torch.arange(capacity).double()[:, None]*torch.arange(capacity).double()[None, :]*(2*math.pi/period)
        self.register_buffer('sin', angle.sin().T.float()[None, :, None, :].contiguous())
        self.register_buffer('cos', angle.cos().T.float()[None, :, None, :].contiguous())
        self.output = nn.Conv2d(2*capacity, capacity, 1, bias=False, device='meta')
        self.output.weight = nn.Parameter(torch.cat([angle.cos(), angle.sin()], 1).float()[:, :, None, None].contiguous())

    def forward(self, q):
        a, b = self.project(q).chunk(2, 1)
        return self.output(torch.cat([a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1))
