"""Exact convolution scheduling probes; no runtime defaults are changed."""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Block, Convolution
from fourier_attention import FourierAttention


def balanced_sum(values):
    while len(values) > 1:
        values = [values[index]+values[index+1] if index+1 < len(values) else values[index]
            for index in range(0, len(values), 2)]
    return values[0]


class UnrolledDepthwise(nn.Module):
    """FP32 oracle for the graph rewrite applied after weight compression."""
    def __init__(self, source):
        super().__init__()
        assert source.groups == source.in_channels == source.out_channels
        assert source.kernel_size == (1, 9) and source.padding == (0, 4)
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, x):
        padded = F.pad(x, (4, 4, 0, 0))
        terms = [padded[..., tap:tap+x.shape[-1]]
            *self.weight[..., tap:tap+1].transpose(0, 1) for tap in range(9)]
        result = balanced_sum(terms)
        return result if self.bias is None else result+self.bias[None, :, None, None]


class FusionConvolution(Convolution):
    def __init__(self, source, norm, split_glu=False, unroll_depth=False):
        super().__init__(source, norm)
        self.split_glu = split_glu
        if split_glu:
            width = self.up.out_channels//2
            projections = []
            for first in (0, width):
                projection = nn.Conv2d(self.up.in_channels, width, 1,
                    bias=self.up.bias is not None, device='meta')
                projection.weight = nn.Parameter(self.up.weight.detach()[first:first+width])
                if self.up.bias is not None:
                    projection.bias = nn.Parameter(self.up.bias.detach()[first:first+width])
                projections.append(projection)
            self.value, self.gate = projections
            del self.up
        if unroll_depth:
            self.depth = UnrolledDepthwise(self.depth)

    def forward(self, x, valid):
        n = self.norm(x)
        if self.split_glu:
            # The sigmoid directly consumes a convolution, making that fusion
            # available without a slicing operation between them.
            gate = self.gate(n).sigmoid()
            value = self.value(n)
        else:
            value, gate = self.up(n).chunk(2, 1)
            gate = gate.sigmoid()
        y = self.depth(value*gate*valid)
        return self.down(self.activation(y*self.scale+self.bias))


class ConvFusionChain(nn.Module):
    def __init__(self, sources, capacity, split_glu=False, unroll_depth=False):
        super().__init__()
        self.blocks = nn.ModuleList()
        for source in sources:
            block = Block(source, capacity)
            block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
            block.conv = FusionConvolution(source.conv, source.norm_conv,
                split_glu=split_glu, unroll_depth=unroll_depth)
            self.blocks.append(block)

    def forward(self, hidden, valid):
        for block in self.blocks:
            hidden = block(hidden, valid)
        return hidden


def unroll_compressed_depthwise(module, capacity, expected_count):
    """Rewrite only depthwise-9 nodes, retaining their existing weight values.

Call on an exported GraphModule AFTER compress(). The weight input can be a
dequantization graph: it is reused unchanged, so the original nine-tap W8
scale per channel is retained. Native convolution may consume compressed
weights directly whereas vector operations may materialize them; that is an
execution tradeoff to measure, not a change to weight quantization accuracy.
"""
    graph = module.graph
    count = 0
    for node in list(graph.nodes):
        if node.op != 'call_function':
            continue
        if node.target == torch.ops.aten.conv2d.default:
            groups = node.args[6] if len(node.args) > 6 else node.kwargs.get('groups', 1)
        elif node.target == torch.ops.aten.convolution.default:
            assert not node.args[6], 'Transpose convolutions are outside this probe'
            groups = node.args[8]
        else:
            continue
        if groups != 1024:
            continue
        value, weight, bias = node.args[:3]
        stride, padding, dilation = node.args[3:6]
        assert list(stride) == [1, 1] and list(padding) == [0, 4] and list(dilation) == [1, 1]
        shape = weight.meta.get('val')
        if shape is not None:
            assert tuple(shape.shape) == (1024, 1, 1, 9), tuple(shape.shape)
        with graph.inserting_before(node):
            padded = graph.call_function(torch.ops.aten.constant_pad_nd.default,
                (value, [4, 4, 0, 0], 0.0))
            terms = []
            for tap in range(9):
                data = graph.call_function(torch.ops.aten.slice.Tensor,
                    (padded, 3, tap, tap+capacity))
                coefficient = graph.call_function(torch.ops.aten.slice.Tensor,
                    (weight, 3, tap, tap+1))
                coefficient = graph.call_function(torch.ops.aten.transpose.int,
                    (coefficient, 0, 1))
                terms.append(graph.call_function(torch.ops.aten.mul.Tensor, (data, coefficient)))
            while len(terms) > 1:
                terms = [graph.call_function(torch.ops.aten.add.Tensor, (terms[index], terms[index+1]))
                    if index+1 < len(terms) else terms[index] for index in range(0, len(terms), 2)]
            result = terms[0]
            if bias is not None:
                bias = graph.call_function(torch.ops.aten.reshape.default, (bias, [1, 1024, 1, 1]))
                result = graph.call_function(torch.ops.aten.add.Tensor, (result, bias))
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        count += 1
    assert count == expected_count, (count, expected_count)
    graph.lint()
    module.recompile()
    return module
