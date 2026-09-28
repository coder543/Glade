"""Qwen-specific Core AI authoring: local audio attention, causal text attention.

All dense work uses channels-first tensors. No ASR generation, KV decoding loop,
context truncation or independent text chunks are introduced by this rewrite.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F


def linear(source):
    result = nn.Conv2d(source.in_features, source.out_features, 1,
                       bias=source.bias is not None, device="meta")
    result.weight = nn.Parameter(source.weight.detach().reshape(source.out_features, source.in_features, 1, 1))
    if source.bias is not None:
        result.bias = nn.Parameter(source.bias.detach())
    return result


class Norm(nn.Module):
    def __init__(self, source, rms=False):
        super().__init__()
        self.rms = rms
        self.epsilon = source.variance_epsilon if rms else source.eps
        self.weight = nn.Parameter(source.weight.detach().reshape(1, -1, 1, 1))
        self.bias = None if rms else nn.Parameter(source.bias.detach().reshape(1, -1, 1, 1))

    def forward(self, x):
        if self.rms:
            scale = x.abs().amax(1, keepdim=True).clamp_min(1)
            y = x / scale
            epsilon = (self.epsilon / scale) / scale
        else:
            y = x - x.mean(1, keepdim=True)
            epsilon = self.epsilon
        y = y * torch.rsqrt(y.square().mean(1, keepdim=True) + epsilon) * self.weight
        return y if self.bias is None else y + self.bias


def attention(q, k, v, scale, mask):
    # Keys are the softmax channel dimension; query positions are contiguous.
    scores = torch.matmul(k.permute(0, 2, 3, 1), (q * scale).transpose(1, 2)).transpose(1, 2)
    probabilities = (scores + mask).softmax(1)
    return torch.matmul(v.transpose(1, 2), probabilities.transpose(1, 2)).transpose(1, 2)


class Subsampling(nn.Module):
    """The original independent 100-mel-frame CNN windows, with no edge halo."""
    def __init__(self, source):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = [copy.deepcopy(x) for x in
            (source.conv2d1, source.conv2d2, source.conv2d3)]
        self.out = linear(source.conv_out)
        self.register_buffer("position", source.positional_embedding.positional_embedding.T[None, :, None, :].clone())

    def forward(self, mel):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x))
        x = self.out(x.reshape(x.shape[0], -1, 1, 13)) + self.position
        return x.permute(2, 1, 0, 3).reshape(1, 1024, 1, -1)


class AudioBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm1 = Norm(source.self_attn_layer_norm)
        self.norm2 = Norm(source.final_layer_norm)
        a = source.self_attn
        self.q, self.k, self.v, self.out = [linear(p) for p in (a.q_proj, a.k_proj, a.v_proj, a.out_proj)]
        self.up, self.down = linear(source.fc1), linear(source.fc2)
        self.head_dim = a.head_dim
        self.scale = a.scaling

    def forward(self, x, mask):
        n = self.norm1(x)
        qs, ks, vs = [p(n).split(self.head_dim, 1) for p in (self.q, self.k, self.v)]
        x = x + self.out(torch.cat([attention(q, k, v, self.scale, mask) for q, k, v in zip(qs, ks, vs)], 1))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class AudioEncoder(nn.Module):
    def __init__(self, source, projector):
        super().__init__()
        self.layers = nn.ModuleList([AudioBlock(x) for x in source.layers])
        self.norm = Norm(source.ln_post)
        self.project1, self.project2 = linear(projector.linear_1), linear(projector.linear_2)

    def forward(self, hidden, valid):
        mask = (1 - valid.transpose(1, 3)) * -40000
        for layer in self.layers:
            hidden = layer(hidden, mask)
        return self.project2(F.gelu(self.project1(self.norm(hidden))))


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=1)
    return x * cos + torch.cat([-b, a], 1) * sin


class TextBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm1, self.norm2 = Norm(source.input_layernorm, True), Norm(source.post_attention_layernorm, True)
        a, m = source.self_attn, source.mlp
        self.q, self.k, self.v, self.out = [linear(p) for p in (a.q_proj, a.k_proj, a.v_proj, a.o_proj)]
        self.qnorm, self.knorm = Norm(a.q_norm, True), Norm(a.k_norm, True)
        self.gate, self.up, self.down = [linear(p) for p in (m.gate_proj, m.up_proj, m.down_proj)]
        self.dim, self.groups, self.scale = a.head_dim, a.num_key_value_groups, a.scaling
        self.mlp_scale = 1.0
        self.cached_query_tile = 0
        self.batch_qk_norm = False

    def normalize_heads(self, x, norm, cos, sin):
        if self.batch_qk_norm:
            heads = x.shape[1] // self.dim
            # Quantization captures a reusable graph at the first capacity.
            # Infer the sequence axis so that graph also accepts later shapes.
            x = norm(x.reshape(heads, self.dim, 1, -1)).reshape(1, heads * self.dim, 1, -1)
            return [rotate(head, cos, sin) for head in x.split(self.dim, 1)]
        return [rotate(norm(head), cos, sin) for head in x.split(self.dim, 1)]

    def forward(self, x, cos, sin, mask):
        n = self.norm1(x)
        qs = self.normalize_heads(self.q(n), self.qnorm, cos, sin)
        ks = self.normalize_heads(self.k(n), self.knorm, cos, sin)
        vs = self.v(n).split(self.dim, 1)
        x = x + self.out(torch.cat([
            attention(q, ks[i // self.groups], vs[i // self.groups], self.scale, mask)
            for i, q in enumerate(qs)], 1))
        n = self.norm2(x)
        gate = self.gate(n)
        # This equivalent SiLU expression was substantially more accurate on
        # ANE in the Parakeet qualification than the native fused activation.
        gate = gate / (1 + torch.exp(-gate))
        return x + self.down(gate * (self.up(n) * self.mlp_scale))

    def cached(self, x, cos, sin, mask, keys, values):
        n = self.norm1(x)
        qs = self.normalize_heads(self.q(n), self.qnorm, cos, sin)
        current_keys = torch.cat(self.normalize_heads(self.k(n), self.knorm, cos, sin), 1)
        current_values = self.v(n)
        ks = torch.cat([keys, current_keys], -1).split(self.dim, 1)
        vs = torch.cat([values, current_values], -1).split(self.dim, 1)
        heads = []
        for i, q in enumerate(qs):
            tile = self.cached_query_tile or q.shape[-1]
            heads.append(torch.cat([attention(q[...,first:first+tile], ks[i // self.groups],
                vs[i // self.groups], self.scale, mask[...,first:first+tile])
                for first in range(0,q.shape[-1],tile)], -1))
        x = x + self.out(torch.cat(heads, 1))
        n = self.norm2(x)
        gate = self.gate(n)
        gate = gate / (1 + torch.exp(-gate))
        return x + self.down(gate * (self.up(n) * self.mlp_scale)), current_keys, current_values


class TextStage(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.layers = nn.ModuleList([TextBlock(x) for x in sources])

    def forward(self, hidden, cos, sin, mask):
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, mask)
        return hidden


class CachedTextStage(nn.Module):
    """Exact causal prefill with bounded queries and all original past keys.

    The host appends returned keys/values to the valid prefix of each layer's
    history. Unused history slots are masked. The current block occupies the
    final key slots, with its original absolute rotary positions.
    """
    def __init__(self, stage):
        super().__init__()
        self.layers = stage.layers

    def forward(self, hidden, cos, sin, mask, keys, values):
        next_keys, next_values = [], []
        for i, layer in enumerate(self.layers):
            hidden, k, v = layer.cached(hidden, cos, sin, mask, keys[i:i+1], values[i:i+1])
            next_keys.append(k); next_values.append(v)
        return hidden, torch.cat(next_keys, 0), torch.cat(next_values, 0)


class TimestampHead(nn.Module):
    """Only selected timestamp positions reach this graph, not all audio/text."""
    def __init__(self, norm, score):
        super().__init__()
        self.norm = Norm(norm, True)
        self.head = linear(score)

    def forward(self, hidden):
        return self.head(self.norm(hidden))


def compress(module, inputs, precision):
    if precision == "fp16":
        return module.half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    # Shift exponent range from the gated activation into quantized weights,
    # preserving the mathematical product and per-output-channel INT8 codes.
    for layer in module.modules():
        if isinstance(layer, TextBlock):
            layer.mlp_scale = 1 / 256
            layer.down.weight.data *= 256
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer = Quantizer(module.eval().float(), config)
    quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()
