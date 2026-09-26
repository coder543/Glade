"""Channels-first standard LayerNorm through Core AI's composite lowering.

Uses TorchConverter's public custom-lowering extension and the ordinary
layer_norm composite used by coreai-torch itself. This is an authoring-time
experiment; it introduces no custom runtime, Metal code, or private ANE API.
"""
import torch
from torch import nn


@torch.library.custom_op('sttcoreai_probe::channel_layer_norm', mutates_args=())
def channel_layer_norm(input: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                       epsilon: float) -> torch.Tensor:
    # Match coreai-torch's native LayerNorm policy: stable FP32 statistics for
    # half inputs, then affine parameters in the original input datatype.
    compute = input.float() if input.dtype == torch.float16 else input
    centered = compute-compute.mean(1, keepdim=True)
    variance = centered.square().mean(1, keepdim=True)
    normalized = (centered*torch.rsqrt(variance+epsilon)).to(input.dtype)
    return normalized*gamma+beta


@channel_layer_norm.register_fake
def channel_layer_norm_fake(input, gamma, beta, epsilon):
    return torch.empty_like(input)


class ChannelNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias
        self.epsilon = source.epsilon

    def forward(self, x):
        return channel_layer_norm(x, self.weight, self.bias, self.epsilon)


def register_lowering(converter):
    # These are the compiler's authoring IR bindings, also used by Apple's
    # documented custom-lowering mechanism. No runtime SPI is called.
    from coreai._compiler.dialects import coreai
    from coreai._compiler.ir import Value
    from coreai_torch import generate_composite_decl
    import numpy as np

    @converter.register_torch_lowering('sttcoreai_probe::channel_layer_norm.default')
    def lower(values_map, node, location):
        x, gamma, beta = [values_map[node.args[i].name] for i in range(3)]
        epsilon = float(node.args[3])
        input_type = x.type.element_type
        declaration = generate_composite_decl(x.context, 'layer_norm',
            ['input', 'gamma', 'beta'], ['output'],
            dict(eps=epsilon, axes=[1], version=1))

        @coreai.graph(private=True, no_inline=True, composite_decl=declaration)
        def layer_norm(input: Value, gamma: Value, beta: Value) -> Value:
            # A recognized composite can choose its native implementation;
            # this definition also specifies a numerically safe fallback.
            compute = coreai.cast(input, np.float32)
            mean = coreai.reduce_mean(compute, [1])
            centered = coreai.broadcasting_sub(compute, mean)
            variance = coreai.reduce_mean(
                coreai.broadcasting_mul(centered, centered), [1])
            inverse_std = coreai.rsqrt(coreai.broadcasting_add(
                variance, coreai.constant(epsilon, dtype=np.float32)))
            normalized = coreai.cast(
                coreai.broadcasting_mul(centered, inverse_std), input_type)
            return coreai.broadcasting_add(
                coreai.broadcasting_mul(normalized, gamma), beta)

        # Return the single Value, not an OpResultList nested in a Python list.
        return layer_norm(x, gamma, beta)[0]

    return converter
