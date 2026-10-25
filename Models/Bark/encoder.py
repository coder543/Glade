"""Bark's equivalent convolution mask placement for native execution."""
from ane import Convolution, Encoder
from conv_fusion import UnrolledDepthwise


class MaskedConvolution(Convolution):
    def __init__(self, source, norm, explicit_depthwise=False):
        super().__init__(source, norm)
        if self.up.bias is not None:
            raise ValueError('pre-GLU masking requires a bias-free pointwise projection')
        if explicit_depthwise:
            self.depth = UnrolledDepthwise(self.depth)

    def forward(self, x, valid):
        # With no projection bias, an invalid position produces a=0 and hence
        # GLU=0. This is equivalent to masking after GLU, while avoiding the
        # native boundary error measured with a post-GLU multiply.
        a, b = self.up(self.norm(x) * valid).chunk(2, 1)
        y = self.depth(a * b.sigmoid())
        return self.down(self.activation(y * self.scale + self.bias))


def encoder(model, capacity, start, stop, explicit_depthwise=False):
    module = Encoder(model, capacity, start=start, stop=stop, relative_attention='fourier')
    for block, source in zip(module.blocks, model.encoder.layers[start:stop]):
        block.conv = MaskedConvolution(source.conv, source.norm_conv, explicit_depthwise)
    return module.eval()
