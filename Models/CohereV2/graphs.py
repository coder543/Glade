"""Channels-first Core AI graphs for the Cohere ASR v2 architecture."""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Models.Cohere.ane import Subsampling, compress
from Models.Parakeet.ane import linear


class RMSNorm(nn.Module):
    def __init__(self, source, heads=1):
        super().__init__()
        self.heads = heads
        self.epsilon = source.variance_epsilon
        self.register_buffer("weight", source.weight.detach().reshape(1, 1, -1, 1, 1))

    def forward(self, x):
        y = x.reshape(x.shape[0], self.heads, -1, x.shape[2], x.shape[3])
        root_epsilon = math.sqrt(self.epsilon)
        divisor = y.abs().amax(2, keepdim=True).clamp_min(root_epsilon * 500) * 0.25
        scaled = y / divisor
        normalized = scaled * torch.rsqrt(scaled.square().mean(2, keepdim=True) + (root_epsilon / divisor).square())
        return (normalized * self.weight).reshape_as(x)


def rope_table(positions, head_width, theta):
    frequencies = theta ** (-torch.arange(0, head_width, 2).float() / head_width)
    angles = positions.float()[:, None] * frequencies
    return angles.cos(), angles.sin()


def rotary(x, cos, sin, heads):
    y = x.reshape(x.shape[0], heads, -1, x.shape[2], x.shape[3])
    left, right = y.chunk(2, dim=2)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=2).reshape_as(x)


def attend(query, key, value, mask, heads, kv_heads):
    """Q is [1,C,1,B]; K/V are [1,C_kv,B,K]; keep N=1 and C-axis softmax."""
    width = query.shape[1] // heads
    groups = heads // kv_heads
    lanes = query.shape[3]
    length = key.shape[3]
    batched = kv_heads * lanes
    q = query.reshape(kv_heads, groups, width, lanes).permute(0, 3, 2, 1).reshape(1, batched, width, groups)
    k = key.reshape(kv_heads, width, lanes, length).permute(0, 2, 3, 1).reshape(1, batched, length, width)
    scores = (k @ q).reshape(kv_heads, lanes, length, groups).permute(2, 0, 3, 1).reshape(1, length, heads, lanes)
    probs = (scores * width**-0.5 + mask).softmax(1)
    p = probs.reshape(length, kv_heads, groups, lanes).permute(1, 3, 0, 2).reshape(1, batched, length, groups)
    v = value.reshape(kv_heads, width, lanes, length).transpose(1, 2).reshape(1, batched, width, length)
    return (v @ p).reshape(kv_heads, lanes, width, groups).permute(0, 3, 2, 1).reshape(1, heads * width, 1, lanes)


def sequence_attention(query, key, value, mask, kv_heads=8):
    """Keep query positions on the contiguous width axis with C-axis softmax."""
    heads = 8
    width = query.shape[1] // heads
    groups = heads // kv_heads
    queries, keys = query.shape[3], key.shape[3]
    if groups == 1:
        q = query.reshape(heads, width, 1, queries)
        k = key.reshape(heads, width, 1, keys)
        v = value.reshape(heads, width, 1, keys)
        scores = (k.permute(0, 2, 3, 1) @ q.transpose(1, 2)).transpose(1, 2)
        probabilities = (scores * width**-0.5 + mask).softmax(1)
        out = (v.transpose(1, 2) @ probabilities.transpose(1, 2)).transpose(1, 2)
        return out.reshape(1, heads * width, 1, queries)
    q = query.reshape(kv_heads, groups, width, queries)
    k = key.reshape(kv_heads, 1, width, keys)
    v = value.reshape(kv_heads, 1, width, keys)
    scores = (k.transpose(2, 3) @ q).permute(0, 2, 1, 3)
    probabilities = (scores * width**-0.5 + mask).softmax(1)
    return (v @ probabilities.permute(0, 2, 1, 3)).reshape(1, heads * width, 1, queries)


class SwiGLU(nn.Module):
    def __init__(self, source, norm, scale=1.0):
        super().__init__()
        self.scale = scale
        self.norm = RMSNorm(norm)
        self.gate = linear(source.gate_proj)
        self.up = linear(source.up_proj)
        self.down = linear(source.down_proj)
        if scale != 1.0:
            self.down.weight = nn.Parameter(self.down.weight.detach() * (1 / scale))

    def forward(self, x):
        y = self.norm(x)
        up = self.up(y)
        if self.scale != 1.0:
            up = up * self.scale
        return self.down(F.silu(self.gate(y)) * up)


def scaled_projection(module, scale):
    if scale != 1:
        module.weight = nn.Parameter(module.weight.detach() * scale)
        if module.bias is not None:
            module.bias = nn.Parameter(module.bias.detach() * scale)
    return module


def convolution(source):
    conv = nn.Conv2d(
        source.in_channels, source.out_channels, (1, source.kernel_size[0]),
        padding=(0, source.padding[0]), dilation=(1, source.dilation[0]),
        groups=source.groups, bias=source.bias is not None, device="meta",
    )
    conv.weight = nn.Parameter(source.weight.detach().unsqueeze(2))
    if source.bias is not None:
        conv.bias = nn.Parameter(source.bias.detach())
    return conv


class EncoderBlock(nn.Module):
    def __init__(self, source, swiglu_scale=1.0):
        super().__init__()
        self.ff1 = SwiGLU(source.feed_forward1, source.norm_feed_forward1, scale=swiglu_scale)
        self.ff2 = SwiGLU(source.feed_forward2, source.norm_feed_forward2, scale=swiglu_scale)
        self.attention_norm = RMSNorm(source.norm_self_att)
        self.q, self.k, self.v, self.out = (
            linear(getattr(source.self_attn, name + "_proj")) for name in ("q", "k", "v", "o")
        )
        self.q_norm = RMSNorm(source.self_attn.q_norm, 8)
        self.k_norm = RMSNorm(source.self_attn.k_norm, 8)
        self.conv_norm = RMSNorm(source.norm_conv)
        self.up = convolution(source.conv.pointwise_conv1)
        self.depth = convolution(source.conv.depthwise_conv)
        self.down = convolution(source.conv.pointwise_conv2)
        bn = source.conv.norm
        scale = bn.weight.detach() * torch.rsqrt(bn.running_var + bn.eps)
        self.register_buffer("conv_scale", scale.reshape(1, -1, 1, 1))
        self.register_buffer("conv_bias", (bn.bias.detach() - bn.running_mean * scale).reshape(1, -1, 1, 1))

    def forward(self, x, valid, cos, sin):
        x = x + 0.5 * self.ff1(x)
        y = self.attention_norm(x)
        q = rotary(self.q_norm(self.q(y)), cos, sin, 8)
        k = rotary(self.k_norm(self.k(y)), cos, sin, 8)
        mask = (1 - valid.transpose(1, 3)) * -40000
        x = x + self.out(sequence_attention(q, k, self.v(y), mask))
        left, right = self.up(self.conv_norm(x)).chunk(2, 1)
        y = self.depth(left * right.sigmoid() * valid)
        x = x + self.down(F.silu(y * self.conv_scale + self.conv_bias))
        return x + 0.5 * self.ff2(x)


class EncoderStage(nn.Module):
    def __init__(self, frames, head_width, theta, final_norm=None, projection=None, tap_layers=()):
        super().__init__()
        self.layers = nn.ModuleList()
        self.tap_layers = tuple(tap_layers)
        cos, sin = rope_table(torch.arange(frames), head_width, theta)
        self.register_buffer("cos", cos.T[None, None, :, None, :].contiguous())
        self.register_buffer("sin", sin.T[None, None, :, None, :].contiguous())
        self.norm = RMSNorm(final_norm) if final_norm is not None else nn.Identity()
        self.project = linear(projection) if projection is not None else nn.Identity()

    def forward(self, hidden, valid):
        frames = hidden.shape[-1]
        cos, sin = self.cos[..., :frames], self.sin[..., :frames]
        taps = []
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, valid, cos, sin)
            if index in self.tap_layers:
                taps.append(hidden)
        projected = self.project(self.norm(hidden))
        return (projected, *taps) if taps else projected


class CrossProjection(nn.Module):
    def __init__(self, model):
        super().__init__()
        layers = model.model.decoder.layers
        self.keys = nn.ModuleList(linear(layer.encoder_attn.k_proj) for layer in layers)
        self.norms = nn.ModuleList(RMSNorm(layer.encoder_attn.k_norm, 8) for layer in layers)
        self.values = nn.ModuleList(linear(layer.encoder_attn.v_proj) for layer in layers)

    def forward(self, encoded):
        keys = [norm(project(encoded)) for project, norm in zip(self.keys, self.norms)]
        return torch.cat(keys, 1), torch.cat([project(encoded) for project in self.values], 1)


class DecoderLayer(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm = RMSNorm(source.input_layernorm)
        self.q, self.k, self.v, self.out = (
            linear(getattr(source.self_attn, name + "_proj")) for name in ("q", "k", "v", "o")
        )
        self.q_norm = RMSNorm(source.self_attn.q_norm, 8)
        self.k_norm = RMSNorm(source.self_attn.k_norm, 4)
        self.cross_norm = RMSNorm(source.post_attention_layernorm)
        self.cross_q = linear(source.encoder_attn.q_proj)
        self.cross_q_norm = RMSNorm(source.encoder_attn.q_norm, 8)
        self.cross_out = linear(source.encoder_attn.o_proj)
        self.ff = SwiGLU(source.mlp, source.final_layernorm)

    def forward(self, x, key, value, cross_key, cross_value, write, self_mask, cross_mask, cos, sin):
        y = self.norm(x)
        q = rotary(self.q_norm(self.q(y)), cos, sin, 8)
        k = rotary(self.k_norm(self.k(y)), cos, sin, 4)
        if write is None:
            key, value = k, self.v(y)
            context = sequence_attention(q, key, value, self_mask, 4)
        else:
            key = key * (1 - write) + k.transpose(2, 3) * write
            value = value * (1 - write) + self.v(y).transpose(2, 3) * write
            context = attend(q, key, value, self_mask, 8, 4)
        x = x + self.out(context)
        cross_q = self.cross_q_norm(self.cross_q(self.cross_norm(x)))
        context = (sequence_attention(cross_q, cross_key, cross_value, cross_mask)
                   if write is None else attend(cross_q, cross_key, cross_value, cross_mask, 8, 8))
        x = x + self.cross_out(context)
        return x + self.ff(x), key, value


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(layer) for layer in model.model.decoder.layers)
        self.norm = RMSNorm(model.model.decoder.norm)
        self.heads = nn.ModuleList()
        for weight in model.proj_out.weight.detach().split(2048):
            head = nn.Conv2d(1024, 2048, 1, bias=False, device="meta")
            head.weight = nn.Parameter(weight[:, :, None, None])
            self.heads.append(head)
        self.register_buffer("indices", torch.arange(2048).float()[None, :, None, None])

    def forward(self, embedding, cross_keys, cross_values, cross_mask, rope_cos, rope_sin, self_mask,
                keys=None, values=None, write=None):
        x = embedding
        cos = rope_cos[:, None]
        sin = rope_sin[:, None]
        next_keys, next_values = [], []
        for index, layer in enumerate(self.layers):
            local = slice(index * 512, (index + 1) * 512)
            cross = slice(index * 1024, (index + 1) * 1024)
            x, key, value = layer(x, keys[:, local] if keys is not None else None,
                                  values[:, local] if values is not None else None, cross_keys[:, cross],
                                  cross_values[:, cross], write, self_mask, cross_mask, cos, sin)
            next_keys.append(key)
            next_values.append(value)
        x = self.norm(x[..., -1:] if write is None else x)
        scores, ids = [], []
        for head in self.heads:
            logits = head(x)
            maximum = logits.amax(1, keepdim=True)
            scores.append(maximum)
            ids.append(torch.where(logits == maximum, self.indices, 2048.).amin(1, keepdim=True))
        return torch.cat(next_keys, 1), torch.cat(next_values, 1), torch.cat(scores + ids, 1)


class BoundaryHead(nn.Module):
    def __init__(self, source, scale=1.0):
        super().__init__()
        self.scale = scale
        self.project = scaled_projection(linear(source.projector.encoder_projection), scale)
        offsets = source.projector.subframe_embeddings.detach().T[None, :, None]
        self.register_buffer("offsets", offsets * scale)
        self.mel = scaled_projection(convolution(source.projector.mel_projection), scale)
        self.convs = nn.ModuleList(convolution(b.conv) for b in source.word_boundary_head.blocks)
        self.outputs = nn.ModuleList(
            scaled_projection(convolution(b.pointwise_conv), scale)
            for b in source.word_boundary_head.blocks
        )
        self.norms = nn.ModuleList(b.norm for b in source.word_boundary_head.blocks)
        self.classifier = convolution(source.word_boundary_head.classifier)
        self.classifier.weight = nn.Parameter(self.classifier.weight.detach() / scale)

    def forward(self, hidden, mel, mask):
        x = (self.project(hidden).transpose(2, 3) + self.offsets).reshape(
            1, self.offsets.shape[1], 1, -1
        ) + self.mel(mel.transpose(1, 2))
        # Masked GroupNorm spans all channels and real mel frames in one group.
        # Two-stage mean + max-abs prescaling avoids FP32 casts so the head stays on ANE.
        density = mask.mean(dim=3, keepdim=True)
        for norm, conv, output in zip(self.norms, self.convs, self.outputs):
            mean = (x * mask).mean(dim=1, keepdim=True).mean(dim=3, keepdim=True) / density
            centered = (x - mean) * mask
            eps_root = math.sqrt(norm.eps) * self.scale
            peak = (centered.abs().amax(dim=1, keepdim=True).amax(dim=3, keepdim=True)
                    .clamp_min(eps_root * 500) * 0.25)
            scaled = centered / peak
            variance = scaled.square().mean(dim=1, keepdim=True).mean(dim=3, keepdim=True) / density
            y = scaled * torch.rsqrt(variance + (eps_root / peak).square())
            y = (y * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]) * mask
            x = x + output(F.gelu(conv(y)))
        return self.classifier(x) * mask
