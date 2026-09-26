"""Exact bounded subsampling for the separate long-context Parakeet bundle.

Only the finite-receptive-field convolution frontend is tiled. The encoder
still receives one complete sequence and uses unrestricted full attention.
"""
import torch
if __package__:
    from .ane import Subsampling
else:
    from ane import Subsampling


class TiledSubsampling(Subsampling):
    def __init__(self, model, tile_frames=192):
        super().__init__(model)
        assert tile_frames >= 32 and tile_frames % 32 == 0
        self.tile_frames = tile_frames
        # Three stride-2, kernel-3 convolutions have a 15-mel-frame receptive
        # field. One encoder frame (8 mel frames) of halo covers either side.
        convolutions = [layer for layer in self.layers if isinstance(layer, torch.nn.Conv2d)]
        spatial = [layer for layer in convolutions if layer.kernel_size != (1, 1)]
        assert len(spatial) == 3 and all(layer.kernel_size == (3, 3)
            and layer.stride == (2, 2) and layer.padding == (1, 1) for layer in spatial)
        assert all(layer.stride == (1, 1) for layer in convolutions if layer.kernel_size == (1, 1))

    def forward(self, mel, mask1, mask2, mask3):
        capacity = mel.shape[-1] // 8
        assert mel.shape[-1] % 8 == 0
        body = self.tile_frames-2
        outputs = []
        for first in range(0, capacity, body):
            end = min(capacity, first+body)
            left, right = max(0, first-1), min(capacity, end+1)
            # At the physical tensor edges keep the original convolution
            # padding, rather than inventing extra bias-bearing input frames.
            tile = mel[..., left*8:right*8]
            masks = [mask[:, :, left*scale:right*scale, :]
                     for mask, scale in [(mask1, 4), (mask2, 2), (mask3, 1)]]
            output = super().forward(tile, *masks)
            outputs.append(output[..., first-left:end-left])
        return torch.cat(outputs, -1)
