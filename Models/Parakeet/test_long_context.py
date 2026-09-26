"""Model-free checks that convolution tiling preserves global edges and masks."""
from types import SimpleNamespace

import torch
from torch import nn

from Models.Parakeet.ane import Subsampling
from Models.Parakeet.long_context import TiledSubsampling


@torch.inference_mode()
def test_tiled_subsampling_preserves_edges_and_partial_lengths():
    torch.manual_seed(37)
    # Keep the real frequency reduction / final flattened width, with a cheap
    # intermediate channel count. Nonzero biases expose invented halo frames.
    layers = nn.ModuleList([
        nn.Conv2d(1, 4, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4), nn.ReLU(),
        nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4), nn.ReLU(),
        nn.Conv2d(4, 256, 1), nn.ReLU(),
    ])
    model = SimpleNamespace(encoder=SimpleNamespace(subsampling=SimpleNamespace(
        layers=layers, linear=nn.Linear(4096, 16))))
    dense, tiled = Subsampling(model).eval(), TiledSubsampling(model, 32).eval()
    for capacity in (32, 64):
        original = torch.randn(1, 1, 128, capacity * 8)
        # Cover empty/full input, partial strides, tile joins and physical edges.
        for valid in (0, 1, 7, 8, 9, 239, 240, 241, capacity * 8 - 1, capacity * 8):
            mel = original.clone()
            mel[..., valid:] = 0
            masks = [(torch.arange(capacity * 8 // scale) < (valid + scale - 1) // scale)
                .float()[None, None, :, None] for scale in (2, 4, 8)]
            expected = dense(mel, *masks)
            actual = tiled(mel, *masks)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
