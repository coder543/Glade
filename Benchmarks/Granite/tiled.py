"""Bounded operations retaining Granite's full recording and attention context.

Encoder tiles carry a complete neighboring attention window on each side at
every layer. Editor attention visits every key tile for every query tile.
Neither boundary is an independent utterance or a truncated attention window.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ane import ConformerBlock, EditorLayer, linear, posterior_pool, rotate


def stabilize_editor(layer):
    """Preserve the product while bounding FP16 intermediate accumulation."""
    layer.mlp_input_scale /= 256
    layer.down.weight = nn.Parameter(layer.down.weight.detach() * (256 * layer.mlp_output_scale))
    if layer.down.bias is not None:
        layer.down.bias = nn.Parameter(layer.down.bias.detach() * layer.mlp_output_scale)
    layer.mlp_output_scale = 1.0
    layer.o.weight = nn.Parameter(layer.o.weight.detach() * layer.residual)
    if layer.o.bias is not None:
        layer.o.bias = nn.Parameter(layer.o.bias.detach() * layer.residual)
    layer.residual = 1.0
    return layer


class EncoderTile(nn.Module):
    def __init__(self, source, index, halo=200):
        super().__init__()
        self.index, self.halo = index, halo
        self.layer = ConformerBlock(source.layers[index])
        self.input = linear(source.input_linear) if index == 0 else nn.Identity()
        self.mid = index + 1 == source.config.self_conditioning_layer
        self.last = index + 1 == len(source.layers)
        self.pool = source.config.bpe_pooling_window
        if self.mid:
            self.out, self.out_mid = linear(source.out), linear(source.out_mid)

    def forward(self, hidden, mask, valid, importance):
        x = self.layer(self.input(hidden), mask, valid)
        if self.mid:
            probs = self.out(x).softmax(dim=1)
            importance = probs[:, 1:].sum(1, keepdim=True) * valid
            x = (x + self.out_mid(probs)) * valid
        # Return complete tensors and select the interior on the host. Output
        # slices otherwise introduce GPU copies around the ANE computation.
        if self.last:
            return x, posterior_pool(x, importance, self.pool)
        if self.mid:
            return x, importance
        return x


class EditorProject(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, cos, sin):
        a = self.layer
        n = a.norm1(hidden)
        q = torch.cat([rotate(q, cos, sin) * a.scale for q in a.q(n).split(a.dim, dim=1)], dim=1)
        k = torch.cat([rotate(k, cos, sin) for k in a.k(n).split(a.dim, dim=1)], dim=1)
        return q, k, a.v(n)


class EditorFinish(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, attended):
        a = self.layer
        x = hidden + a.o(attended) * a.residual
        n = a.norm2(x)
        return x + a.down(F.silu(a.gate(n)) * (a.up(n) * a.mlp_input_scale)) * a.mlp_output_scale


class AttentionTile(nn.Module):
    """Per-key-tile normalized means plus statistics for an exact softmax merge.

The host combines tile means using exp(max_i - global_max) * sum_i. Keeping
this small reduction in FP32 avoids accumulation/overflow in long FP16 sums.
Q is already scaled. GQA shares four K/V heads across sixteen Q heads.
"""
    def forward(self, query, key, value, mask):
        qs = query.split(128, dim=1)
        ks, vs = key.split(128, dim=1), value.split(128, dim=1)
        means, maxima, masses = [], [], []
        for i, q in enumerate(qs):
            score = torch.matmul(ks[i // 4].permute(0, 2, 3, 1), q.transpose(1, 2)).transpose(1, 2) + mask
            maximum = score.amax(1, keepdim=True)
            p = (score - maximum).exp()
            mass = p.sum(1, keepdim=True)
            probability = score.softmax(dim=1)
            mean = torch.matmul(vs[i // 4].transpose(1, 2), probability.transpose(1, 2)).transpose(1, 2)
            means.append(mean)
            maxima.append(maximum)
            masses.append(mass)
        return torch.cat(means, 1), torch.cat(maxima, 1), torch.cat(masses, 1)


def merge_attention(mean, maximum, mass, next_mean, next_maximum, next_mass):
    """FP32 stable combination, also used by the numerical regression test."""
    m = torch.maximum(maximum, next_maximum)
    old_mass = mass * (maximum - m).exp()
    new_mass = next_mass * (next_maximum - m).exp()
    total = old_mass + new_mass
    groups = mean.shape[1] // maximum.shape[1]
    output = mean * (old_mass / total).repeat_interleave(groups, dim=1)
    output += next_mean * (new_mass / total).repeat_interleave(groups, dim=1)
    return output, m, total
