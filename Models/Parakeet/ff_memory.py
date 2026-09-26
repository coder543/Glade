"""Exact feed-forward channel tiling experiments, disabled in normal exports.

The hidden activation is streamed in channel slices before summing each slice's
down projection. This changes floating-point accumulation order, and independently
compressing the down-projection slices changes their INT8 scales. Both numerical
effects require full-model quality checks before adoption.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ane import FeedForward, Norm


def sliced_projection(weight, bias=None):
    layer = nn.Conv2d(weight.shape[1], weight.shape[0], 1,
        bias=bias is not None, device='meta')
    layer.weight = nn.Parameter(weight.detach().clone()[:, :, None, None])
    if bias is not None:
        layer.bias = nn.Parameter(bias.detach().clone())
    return layer


class StreamedFeedForward(nn.Module):
    """Preserve every hidden unit, projecting each channel tile immediately."""
    def __init__(self, source, norm, hidden_tile=1024, spatial_tile=0):
        super().__init__()
        self.norm = Norm(norm)
        self.spatial_tile = spatial_tile
        self.hidden_tile = hidden_tile
        self.up = nn.ModuleList()
        self.down = nn.ModuleList()
        up, down = source.linear1, source.linear2
        assert 0 < hidden_tile <= up.out_features
        assert up.out_features % hidden_tile == 0
        for start in range(0, up.out_features, hidden_tile):
            stop = start+hidden_tile
            self.up.append(sliced_projection(up.weight[start:stop],
                None if up.bias is None else up.bias[start:stop]))
            # Apply the original down bias once, in the first contribution.
            self.down.append(sliced_projection(down.weight[:, start:stop],
                down.bias if start == 0 else None))

    def project(self, normalized):
        result = None
        for up, down in zip(self.up, self.down):
            contribution = down(F.silu(up(normalized)))
            result = contribution if result is None else result+contribution
        return result

    def forward(self, x):
        normalized = self.norm(x)
        if not self.spatial_tile:
            return self.project(normalized)
        return torch.cat([self.project(normalized[..., start:start+self.spatial_tile])
            for start in range(0, x.shape[-1], self.spatial_tile)], -1)


def replace_feed_forwards(block, source, hidden_tile=1024, spatial_tile=0):
    """Apply before compression; keep attention and convolution unchanged."""
    for name, feed, norm in (
        ('ff1', 'feed_forward1', 'norm_feed_forward1'),
        ('ff2', 'feed_forward2', 'norm_feed_forward2')):
        setattr(block, name, StreamedFeedForward(getattr(source, feed),
            getattr(source, norm), hidden_tile, spatial_tile))
    return block


def activation_estimate(capacity, hidden_tile, spatial_tile=0, lanes=1):
    """Logical payload estimates, not claims about physical compiler liveness."""
    width = min(capacity, spatial_tile or capacity)
    full = 2*1024*capacity*lanes
    tile_output = 2*1024*width*lanes
    intermediate = 2*hidden_tile*width*lanes
    return dict(
        original_hidden_bytes=2*4096*capacity*lanes,
        tiled_hidden_bytes=intermediate,
        residual_and_normalized_input_bytes=2*full,
        accumulator_and_contribution_bytes=2*tile_output,
        conservative_live_activation_bytes=2*full+2*tile_output+intermediate,
        one_projection_fp16_weight_bytes=2*hidden_tile*1024,
        one_projection_int8_weight_bytes=hidden_tile*1024,
        assumption='A compiler may stream branches, materialize them together, or choose its own tiles. '
            'The estimate includes both residual and normalized inputs and both output buffers; '
            'it excludes compiler padding, internal accumulation, and other block operations.')
