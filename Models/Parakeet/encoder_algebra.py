"""Isolated, semantics-preserving encoder algebra experiments.

None is enabled by the runtime/exporter. Affine folding changes the tensors
which are subsequently quantized, so FP32 equivalence alone is insufficient
for adoption: compiled transcription accuracy must also be measured.
"""
import torch
from torch import nn
from ane import Block, Norm
from layout_attention import LayoutAttention


class Standardize(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        y = x-x.mean(1, keepdim=True)
        return y*torch.rsqrt(y.square().mean(1, keepdim=True)+self.epsilon)


def fold_norm_affine(norm, projections):
    """Move LayerNorm's final affine transform into each following projection."""
    assert isinstance(norm, Norm)
    gamma, beta = norm.weight.detach().flatten(), norm.bias.detach().flatten()
    for projection in projections:
        assert projection.groups == 1 and projection.kernel_size == (1, 1)
        weight = projection.weight.detach()
        bias = torch.mv(weight[:, :, 0, 0], beta)
        if projection.bias is not None:
            bias = bias+projection.bias.detach()
        projection.weight = nn.Parameter(weight*gamma[None, :, None, None])
        projection.bias = nn.Parameter(bias)
    return Standardize(norm.epsilon)


def fold_convolution_bn(convolution):
    """Channelwise BN follows a depthwise convolution and precedes SiLU."""
    scale, bias = convolution.scale.flatten(), convolution.bias.flatten()
    convolution.depth.weight = nn.Parameter(
        convolution.depth.weight.detach()*scale[:, None, None, None])
    old_bias = convolution.depth.bias
    convolution.depth.bias = nn.Parameter(bias.clone() if old_bias is None else
        old_bias.detach()*scale+bias)
    # Identity constants let export remove the old affine expression without
    # changing the Convolution class or its parameter names/quantization rule.
    convolution.scale.fill_(1)
    convolution.bias.zero_()


def scale_projection(projection, scale):
    projection.weight = nn.Parameter(projection.weight.detach()*scale)
    if projection.bias is not None:
        projection.bias = nn.Parameter(projection.bias.detach()*scale)


class GroupedSinusoidalRelative(nn.Module):
    """Group relative convolutions while keeping dynamic attention per head."""
    def __init__(self, original):
        super().__init__()
        self.heads = len(original)
        capacity = original[0].output.out_channels
        self.project = nn.Conv2d(128*self.heads, 1024*self.heads, 1,
            groups=self.heads, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat(
            [head.project.weight.detach() for head in original], 0))
        self.output = nn.Conv2d(1024*self.heads, capacity*self.heads, 1,
            groups=self.heads, bias=False, device='meta')
        self.output.weight = nn.Parameter(torch.cat(
            [head.output.weight.detach() for head in original], 0))
        self.register_buffer('sin', original[0].sin.detach())
        self.register_buffer('cos', original[0].cos.detach())
        self.capacity = capacity

    def forward(self, q):
        projected = self.project(q)
        rotated = []
        for head in range(self.heads):
            a, b = projected[:, head*1024:(head+1)*1024].chunk(2, 1)
            rotated.append(torch.cat(
                [a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1))
        return self.output(torch.cat(rotated, 1))


class AlgebraAttention(LayoutAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.score_scale = 128**-0.5
        self.relative_bias_folded = False

    def forward(self, x, valid):
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            score = torch.matmul(ki.permute(0, 2, 3, 1),
                (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            relative_input = qi if self.relative_bias_folded else qi+self.v_bias[:, part]
            relative = self.relative[head](relative_input)
            prob = ((score+relative)*self.score_scale+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1, 2),
                prob.transpose(1, 2)).transpose(1, 2))
        return self.out(torch.cat(outputs, 1))


class GroupedRelativeAttention(AlgebraAttention):
    def __init__(self, source, norm, capacity, group):
        super().__init__(source, norm, capacity, factor_relative=True)
        assert group in (1, 2, 4, 8)
        self.group = group
        self.relative = nn.ModuleList([GroupedSinusoidalRelative(self.relative[i:i+group])
            for i in range(0, 8, group)])

    def forward(self, x, valid):
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for group_index, first in enumerate(range(0, 8, self.group)):
            channels = slice(first*128, (first+self.group)*128)
            relative_input = q[:, channels] if self.relative_bias_folded else q[:, channels]+self.v_bias[:, channels]
            relatives = self.relative[group_index](relative_input)
            for local_head in range(self.group):
                head = first+local_head
                part = slice(head*128, (head+1)*128)
                qi, ki, vi = q[:, part], k[:, part], v[:, part]
                score = torch.matmul(ki.permute(0, 2, 3, 1),
                    (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
                relative = relatives[:, local_head*x.shape[-1]:(local_head+1)*x.shape[-1]]
                prob = ((score+relative)*self.score_scale+mask).softmax(1)
                outputs.append(torch.matmul(vi.transpose(1, 2),
                    prob.transpose(1, 2)).transpose(1, 2))
        return self.out(torch.cat(outputs, 1))


class SpatialSinusoidalRelative(nn.Module):
    """Share the identical output basis over heads as independent spatial rows."""
    def __init__(self, original, group):
        super().__init__()
        self.group = group
        self.projects = nn.ModuleList()
        for first in range(0, 8, group):
            project = nn.Conv2d(128*group, 1024*group, 1, groups=group,
                bias=False, device='meta')
            project.weight = nn.Parameter(torch.cat(
                [head.project.weight.detach() for head in original[first:first+group]], 0))
            self.projects.append(project)
        self.output = original[0].output
        self.register_buffer('sin', original[0].sin.detach())
        self.register_buffer('cos', original[0].cos.detach())

    def forward(self, q):
        rotated = []
        for group_index, first in enumerate(range(0, 8, self.group)):
            projected = self.projects[group_index](q[:, first*128:(first+self.group)*128])
            for head in range(self.group):
                a, b = projected[:, head*1024:(head+1)*1024].chunk(2, 1)
                rotated.append(torch.cat(
                    [a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1))
        # H contains independent head/lane rows; the1x1 kernel never mixes them.
        return self.output(torch.cat(rotated, 2))


class SpatialRelativeAttention(AlgebraAttention):
    def __init__(self, source, norm, capacity, group):
        super().__init__(source, norm, capacity, factor_relative=True)
        assert group in (1, 2, 4, 8)
        self.relative = SpatialSinusoidalRelative(self.relative, group)

    def forward(self, x, valid):
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        relatives = self.relative(q if self.relative_bias_folded else q+self.v_bias)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        height = x.shape[2]
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            score = torch.matmul(ki.permute(0, 2, 3, 1),
                (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            relative = relatives[:, :, head*height:(head+1)*height]
            prob = ((score+relative)*self.score_scale+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1, 2),
                prob.transpose(1, 2)).transpose(1, 2))
        return self.out(torch.cat(outputs, 1))


def fold_attention_constants(attention, scale_query=False, fold_relative_bias=False):
    if scale_query:
        scale = 128**-0.5
        scale_projection(attention.q, scale)
        # Attention originally keeps detached views into checkpoint buffers.
        # Replace them, rather than modifying the independent source oracle.
        attention.u = attention.u*scale
        attention.v_bias = attention.v_bias*scale
        attention.score_scale = 1.0
    if fold_relative_bias:
        projections = (attention.relative.projects if isinstance(attention.relative, SpatialSinusoidalRelative)
            else [relative.project for relative in attention.relative])
        offset = 0
        for project in projections:
            groups = project.groups
            weight = project.weight.detach().reshape(groups, project.out_channels//groups,
                project.in_channels//groups)
            relative_bias = attention.v_bias.flatten()[offset:offset+project.in_channels]
            projected_bias = torch.einsum('goi,gi->go', weight,
                relative_bias.reshape(groups, project.in_channels//groups)).flatten()
            project.bias = nn.Parameter(projected_bias if project.bias is None else
                project.bias.detach()+projected_bias)
            offset += project.in_channels
        assert offset == 1024
        attention.relative_bias_folded = True


class AlgebraBlock(Block):
    def __init__(self, source, capacity, fold_constants=False, fold_affine=False,
                 relative_group=0, spatial_relative_output=False, scale_query=False,
                 fold_relative_bias=False):
        super().__init__(source, capacity)
        if spatial_relative_output:
            self.attention = SpatialRelativeAttention(source.self_attn,
                source.norm_self_att, capacity, relative_group or 1)
        elif relative_group:
            self.attention = GroupedRelativeAttention(source.self_attn,
                source.norm_self_att, capacity, relative_group)
        else:
            self.attention = AlgebraAttention(source.self_attn, source.norm_self_att,
                capacity, factor_relative=True)
        fold_attention_constants(self.attention, scale_query, fold_relative_bias)
        self.ff_scale = 0.5
        if fold_constants:
            fold_convolution_bn(self.conv)
            scale_projection(self.ff1.down, 0.5)
            scale_projection(self.ff2.down, 0.5)
            self.ff_scale = 1.0
        if fold_affine:
            for ff in (self.ff1, self.ff2):
                ff.norm = fold_norm_affine(ff.norm, [ff.up])
            self.conv.norm = fold_norm_affine(self.conv.norm, [self.conv.up])
            self.attention.norm = fold_norm_affine(self.attention.norm,
                [self.attention.q, self.attention.k, self.attention.v])

    def forward(self, x, valid):
        x = x+self.ff_scale*self.ff1(x)
        x = x+self.attention(x, valid)
        x = x+self.conv(x, valid)
        return self.norm(x+self.ff_scale*self.ff2(x))
