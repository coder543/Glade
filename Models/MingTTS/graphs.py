"""Ming 3.0 TTS dense graphs with explicit, bounded Qwen KV state.

The implementation follows inclusionAI/Ming-3.0-tts (MIT). Core AI assets
contain channel-first projections; orchestration, sampling and FFT remain
outside the graphs so their states and numerical conventions stay explicit.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Module):
    def __init__(self, weight, bias=None, reduction_channels=256):
        super().__init__()
        width = weight.shape[1]
        step = reduction_channels or width
        self.parts = nn.ModuleList()
        self.ranges = []
        for start in range(0, width, step):
            end = min(start + step, width)
            part = nn.Conv2d(end - start, weight.shape[0], 1, bias=False)
            part.weight = nn.Parameter(weight[:, start:end, None, None].clone())
            self.parts.append(part)
            self.ranges.append((start, end))
        self.bias = (
            nn.Parameter(bias[None, :, None, None].clone())
            if bias is not None
            else None
        )

    def forward(self, value):
        result = self.parts[0](value[:, self.ranges[0][0] : self.ranges[0][1]])
        for part, (start, end) in zip(self.parts[1:], self.ranges[1:]):
            result = result + part(value[:, start:end])
        return result if self.bias is None else result + self.bias


def projection(state, name, reduction_channels, output_scale=1.0):
    weight, bias = state[name + ".weight"], state.get(name + ".bias")
    if output_scale != 1.0:
        weight = weight * output_scale
        bias = bias * output_scale if bias is not None else None
    return Projection(weight, bias, reduction_channels)


class RMSNorm(nn.Module):
    def __init__(self, weight, epsilon=1e-6, statistics_precision="scaled-fp16"):
        super().__init__()
        if statistics_precision not in ("scaled-fp16", "fp32", "bounded-fp16"):
            raise ValueError(f"Unknown normalization precision: {statistics_precision}")
        self.statistics_precision = statistics_precision
        self.weight = nn.Parameter(weight[None, :, None, None].clone())
        self.epsilon = epsilon

    def forward(self, value):
        if self.statistics_precision == "bounded-fp16":
            # epsilon already includes the language residual scale squared.
            # Divide once so a small intermediate ratio is not flushed before
            # its rescaling. |scaled| <= 4 bounds both squares and their sum.
            # At zero input, the epsilon term is 1/125² = 6.4e-5, a normal
            # FP16 number. For large activations its underflow is negligible.
            root_epsilon = math.sqrt(self.epsilon)
            divisor = value.abs().amax(1, keepdim=True).clamp_min(root_epsilon * 500) * 0.25
            scaled = value / divisor
            epsilon_term = (root_epsilon / divisor).square()
            return scaled * torch.rsqrt(scaled.square().mean(1, keepdim=True) + epsilon_term) * self.weight
        if self.statistics_precision == "fp32":
            # Match upstream Qwen RMSNorm: accumulate statistics in FP32,
            # then return the normalized activation in the incoming dtype.
            full = value.float()
            normalized = full * torch.rsqrt(full.square().mean(1, keepdim=True) + self.epsilon)
            return (normalized * self.weight.float()).to(value.dtype)
        # Reducing the magnitude avoids FP16 square overflow while preserving
        # the same epsilon and result algebraically.
        scaled = value * 0.25
        return (
            scaled
            * torch.rsqrt(scaled.square().mean(1, keepdim=True) + self.epsilon / 16)
            * self.weight
        )


def rotate_halves(value, cos, sin):
    first, second = value.chunk(2, dim=1)
    return value * cos + torch.cat((-second, first), dim=1) * sin


class QwenBlock(nn.Module):
    def __init__(self, state, prefix, reduction_channels=256, normalization="scaled-fp16", attention="repeated-kv", residual_scale=1.0):
        super().__init__()
        if attention not in ("repeated-kv", "per-head"):
            raise ValueError(f"Unknown attention formulation: {attention}")
        self.attention = attention
        self.input_norm = RMSNorm(state[prefix + "input_layernorm.weight"], epsilon=1e-6 * residual_scale**2, statistics_precision=normalization)
        self.post_norm = RMSNorm(state[prefix + "post_attention_layernorm.weight"], epsilon=1e-6 * residual_scale**2, statistics_precision=normalization)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(
                self,
                name,
                projection(state, prefix + "self_attn." + name, reduction_channels,
                           residual_scale if name == "o_proj" else 1.0),
            )
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(
                self,
                name,
                projection(state, prefix + "mlp." + name, reduction_channels,
                           residual_scale if name == "down_proj" else 1.0),
            )

    def forward(self, hidden, cos, sin, mask, keys, values):
        lanes, positions = hidden.shape[2:]
        normalized = self.input_norm(hidden)
        query = self.q_proj(normalized).reshape(14, 64, lanes, positions)
        key = self.k_proj(normalized).reshape(2, 64, lanes, positions)
        value = self.v_proj(normalized)
        query = rotate_halves(query, cos, sin)
        key = rotate_halves(key, cos, sin).reshape(1, 128, lanes, positions)
        all_keys = torch.cat((keys, key), dim=-1).reshape(2, 64, lanes, -1)
        all_values = torch.cat((values, value), dim=-1).reshape(2, 64, lanes, -1)
        if self.attention == "per-head":
            # Keep each query head and its shared KV head explicit. This avoids
            # relying on the compiler to infer GQA groups from repeated K/V.
            attended_heads = []
            for head in range(14):
                kv_head = head // 7
                head_key = all_keys[kv_head:kv_head + 1]
                head_value = all_values[kv_head:kv_head + 1]
                head_query = query[head:head + 1]
                score = torch.matmul(
                    head_key.permute(0, 2, 3, 1), (head_query * 0.125).transpose(1, 2)
                ).transpose(1, 2)
                probabilities = (score + mask).softmax(1)
                attended_heads.append(torch.matmul(
                    head_value.transpose(1, 2), probabilities.transpose(1, 2)
                ).transpose(1, 2))
            attended = torch.cat(attended_heads, dim=1)
        else:
            # Qwen GQA repeats each KV head seven times, in consecutive groups.
            all_keys = all_keys.repeat_interleave(7, dim=0)
            all_values = all_values.repeat_interleave(7, dim=0)
            score = torch.matmul(
                all_keys.permute(0, 2, 3, 1), (query * 0.125).transpose(1, 2)
            ).transpose(1, 2)
            probabilities = (score + mask).softmax(1)
            attended = (
                torch.matmul(all_values.transpose(1, 2), probabilities.transpose(1, 2))
                .transpose(1, 2)
                .reshape(1, 896, lanes, positions)
            )
        hidden = hidden + self.o_proj(attended)
        normalized = self.post_norm(hidden)
        hidden = hidden + self.down_proj(
            F.silu(self.gate_proj(normalized)) * self.up_proj(normalized)
        )
        return hidden, key, value


class QwenGroup(nn.Module):
    def __init__(
        self,
        state,
        prefix,
        start,
        count,
        *,
        final_norm=False,
        output_projection=None,
        reduction_channels=256,
        normalization="scaled-fp16",
        attention="repeated-kv",
        residual_scale=1.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            QwenBlock(
                state, f"{prefix}.layers.{index}.", reduction_channels, normalization, attention, residual_scale
            )
            for index in range(start, start + count)
        )
        self.norm = RMSNorm(state[prefix + ".norm.weight"], epsilon=1e-6 * residual_scale**2, statistics_precision=normalization) if final_norm else None
        self.output = (
            projection(state, output_projection, reduction_channels)
            if output_projection is not None
            else None
        )

    def forward(self, hidden, cos, sin, mask, keys, values):
        next_keys, next_values = [], []
        for index, layer in enumerate(self.layers):
            hidden, key, value = layer(
                hidden,
                cos,
                sin,
                mask,
                keys[:, index * 128 : (index + 1) * 128],
                values[:, index * 128 : (index + 1) * 128],
            )
            next_keys.append(key)
            next_values.append(value)
        if self.norm is not None:
            hidden = self.norm(hidden)
        result = (hidden, torch.cat(next_keys, 1), torch.cat(next_values, 1))
        if self.output is not None:
            result += (self.output(hidden),)
        return result


class DiTBlock(nn.Module):
    def __init__(self, state, prefix, inv_freq, positions, reduction_channels=256, normalization="scaled-fp16", independent_attention_lanes=False):
        super().__init__()
        self.independent_attention_lanes = independent_attention_lanes
        self.norm1 = RMSNorm(state[prefix + "norm1.weight"], statistics_precision=normalization)
        self.norm2 = RMSNorm(state[prefix + "norm2.weight"], statistics_precision=normalization)
        for name in ("to_q", "to_k", "to_v"):
            # x-transformers applies rotary embeddings to adjacent pairs.
            # Reorder Q/K output channels into halves for channel-first RoPE.
            weight = state[prefix + "attn." + name + ".weight"]
            bias = state[prefix + "attn." + name + ".bias"]
            if name != "to_v":
                weight = weight.reshape(16, 64, 1024)
                weight = torch.cat((weight[:, 0::2], weight[:, 1::2]), 1).reshape(
                    1024, 1024
                )
                bias = bias.reshape(16, 64)
                bias = torch.cat((bias[:, 0::2], bias[:, 1::2]), 1).reshape(1024)
            setattr(self, name, Projection(weight, bias, reduction_channels))
        self.out = projection(state, prefix + "attn.to_out.0", reduction_channels)
        self.up = projection(state, prefix + "mlp.ff.0.0", reduction_channels)
        self.down = projection(state, prefix + "mlp.ff.2", reduction_channels)
        angles = torch.arange(positions)[:, None] * inv_freq.float()[None]
        self.register_buffer("cos", angles.cos().repeat(1, 2).T[None, :, None])
        self.register_buffer("sin", angles.sin().repeat(1, 2).T[None, :, None])

    def forward(self, hidden):
        batch, _, lanes, positions = hidden.shape
        normalized = self.norm1(hidden)
        query = self.to_q(normalized).reshape(batch * 16, 64, lanes, positions)
        key = self.to_k(normalized).reshape(batch * 16, 64, lanes, positions)
        value = self.to_v(normalized).reshape(batch * 16, 64, lanes, positions)
        query = rotate_halves(query, self.cos, self.sin)
        key = rotate_halves(key, self.cos, self.sin)
        def attend(query, key, value):
            score = torch.matmul(
                key.permute(0, 2, 3, 1), (query * 0.125).transpose(1, 2)
            ).transpose(1, 2)
            return torch.matmul(value.transpose(1, 2), score.softmax(1).transpose(1, 2)).transpose(1, 2)
        if self.independent_attention_lanes:
            # Keep the aggregator's two-token softmaxes independent: Core AI's
            # ANE lowering fails on that reduction with multiple spatial lanes.
            # The expensive projections and feed-forward layers remain batched.
            attended = torch.cat([attend(query[:, :, i:i+1], key[:, :, i:i+1], value[:, :, i:i+1])
                                  for i in range(lanes)], dim=2)
        else:
            attended = attend(query, key, value)
        attended = attended.reshape(batch, 1024, lanes, positions)
        hidden = hidden + self.out(attended)
        return hidden + self.down(
            F.gelu(self.up(self.norm2(hidden)), approximate="tanh")
        )


class AudioAggregator(nn.Module):
    def __init__(self, state, reduction_channels=256, normalization="scaled-fp16"):
        super().__init__()
        prefix = "linear_proj_audio."
        self.input = projection(state, prefix + "x_embedder", reduction_channels)
        self.cls = nn.Parameter(
            state[prefix + "word_embedder.weight"].T[None, :, None].clone()
        )
        self.blocks = nn.ModuleList(
            DiTBlock(
                state,
                prefix + f"blocks.{index}.",
                state[prefix + "rotary_embed.inv_freq"],
                2,
                reduction_channels,
                normalization,
                independent_attention_lanes=True,
            )
            for index in range(8)
        )
        self.norm = RMSNorm(state[prefix + "final_layer.norm_final.weight"], statistics_precision=normalization)
        self.output = projection(state, prefix + "final_layer.linear", reduction_channels)

    def forward(self, latent):
        hidden = torch.cat((self.cls.expand(-1, -1, latent.shape[2], -1), self.input(latent)), -1)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.norm(hidden[..., :1]))


class FlowVelocity(nn.Module):
    def __init__(self, state, reduction_channels=256, normalization="scaled-fp16"):
        super().__init__()
        prefix = "flowloss.cfm.model."
        self.input = projection(state, prefix + "x_embedder", reduction_channels)
        self.condition = projection(
            state, prefix + "c_embedder.cond_embedder", reduction_channels
        )
        self.blocks = nn.ModuleList(
            DiTBlock(
                state,
                prefix + f"blocks.{index}.",
                state[prefix + "rotary_embed.inv_freq"],
                3,
                reduction_channels,
                normalization,
            )
            for index in range(8)
        )
        self.norm = RMSNorm(state[prefix + "final_layer.norm_final.weight"], statistics_precision=normalization)
        self.output = projection(state, prefix + "final_layer.linear", reduction_channels)

    def forward(self, noise, condition, history, time_features):
        # CFG nulls only the LLM condition: history and current noise remain.
        condition = torch.cat((condition, torch.zeros_like(condition)), dim=0)
        history = torch.cat((history, history), dim=0)
        noise = torch.cat((noise, noise), dim=0)
        hidden = torch.cat(
            (
                time_features + self.condition(condition),
                self.input(history),
                self.input(noise),
            ),
            dim=-1,
        )
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.norm(hidden[..., -1:]))


def flow_schedule():
    values = torch.tensor((0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32)).float() / 32
    return values - (torch.cos(torch.pi / 2 * values) - 1 + values)


def time_features(state, time):
    half = 128
    frequencies = torch.exp(torch.arange(half) * (-math.log(10000) / (half - 1)))
    angles = time[..., None] * 1000 * frequencies
    hidden = torch.cat((angles.sin(), angles.cos()), dim=-1)
    prefix = "flowloss.cfm.model.t_embedder.time_mlp."
    hidden = F.silu(F.linear(hidden, state[prefix + "0.weight"], state[prefix + "0.bias"]))
    return F.linear(hidden, state[prefix + "2.weight"], state[prefix + "2.bias"])


def qwen_inputs(count, capacity, layers, *, offset=0, past=0, window=None, lanes=1):
    position = torch.arange(count) + offset
    angles = position[:, None] * torch.exp(
        torch.arange(32)[None] * (-math.log(1000000) / 32)
    )
    cos, sin = (function(angles).repeat(1, 2).T[None, :, None] for function in (torch.cos, torch.sin))
    previous = torch.arange(capacity) + offset - past
    all_positions = torch.cat((previous, position))
    valid = torch.cat((torch.arange(capacity) < past, torch.ones(count, dtype=torch.bool)))
    distance = position[None] - all_positions[:, None]
    allowed = valid[:, None] & (distance >= 0)
    if window is not None:
        allowed &= distance < window
    mask = torch.where(allowed, 0.0, -40000.0)[None, :, None]
    inputs = dict(
        hidden=torch.zeros(1, 896, 1, count),
        cos=cos,
        sin=sin,
        mask=mask,
        keys=torch.zeros(1, layers * 128, 1, capacity),
        values=torch.zeros(1, layers * 128, 1, capacity),
    )
    return {name: value.expand(-1, -1, lanes, -1).contiguous() for name, value in inputs.items()}
