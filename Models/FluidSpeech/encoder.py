"""Finite-input FrameCleaner in the existing BC1S subsampling graph."""
import torch
from torch import nn
from Parakeet.ane import Norm, linear


class FrameCleaner(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm = Norm(source.ln)
        self.down, self.up = linear(source.down), linear(source.up)
        c = source.mix
        assert c.kernel_size == (15,) and c.padding == (7,)
        assert c.groups == c.in_channels == c.out_channels == 1024
        self.mix = nn.Conv2d(1024, 1024, (1, 15), padding=(0, 7), groups=1024, device='meta')
        self.mix.weight = nn.Parameter(c.weight.detach().unsqueeze(2))
        self.mix.bias = nn.Parameter(c.bias.detach())

    def forward(self, x, physical):
        # NeMo retains one padded mel frame through the subsampler. The extra
        # block sees that physical extent, not the Conformer's shorter valid
        # length. Mask AFTER projection so affine bias cannot fabricate future
        # context beyond the actual finite input to the 15-tap convolution.
        h = self.down(self.norm(x)) * physical
        return x + self.up(torch.nn.functional.gelu(self.mix(h)))
