"""Equivalent attention formulations, including the tested sinusoidal path."""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Attention, Norm


class NativeNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().flatten())
        self.bias = nn.Parameter(source.bias.detach().flatten())
        self.epsilon = source.epsilon

    def forward(self, x):
        # Preserve a high-level LayerNorm through Core AI's composite lowering.
        y = x.transpose(1, 3)
        y = F.layer_norm(y, (x.shape[1],), self.weight, self.bias, self.epsilon)
        return y.transpose(1, 3)


def replace_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, Norm):
            setattr(module, name, NativeNorm(child))
        else:
            replace_norms(child)


class BoundedVarianceNorm(Norm):
    """Scale centered values before squaring, preserving the original epsilon.

    sum((x/sqrt(C))**2) equals mean(x**2) but avoids overflowing individual
    squares in half precision when the channel variance itself is representable.
    """
    def __init__(self, source):
        nn.Module.__init__(self)
        self.weight, self.bias, self.epsilon = source.weight, source.bias, source.epsilon

    def forward(self, x):
        y = x-x.mean(1, keepdim=True)
        variance = (y*(x.shape[1]**-0.5)).square().sum(1, keepdim=True)
        return y*torch.rsqrt(variance+self.epsilon)*self.weight+self.bias


def bound_norm_variance(module):
    for name, child in list(module.named_children()):
        if isinstance(child, Norm):
            setattr(module, name, BoundedVarianceNorm(child))
        else:
            bound_norm_variance(child)


class SinusoidalRelative(nn.Module):
    """Evaluate PE(query-key) by angle subtraction, without indexed lookup.

    If (a,b) are the query projected into the original sine/cosine basis, use
    (a*sin(q)+b*cos(q))*cos(k) + (b*sin(q)-a*cos(q))*sin(k).
    This is the same relative score, with ordinary dense operations replacing
    the query-dependent gather. No frequency or relative position is omitted.
    FP16 operation order differs and must be checked on full transcriptions.
    """
    def __init__(self, weight, capacity, output_weight):
        super().__init__()
        self.project = nn.Conv2d(128, 1024, 1, bias=False, device='meta')
        # Group sine and cosine coordinates into contiguous channel halves.
        self.project.weight = nn.Parameter(torch.cat(
            [weight[:, 0::2].T, weight[:, 1::2].T], 0).contiguous()[:, :, None, None])
        angles = torch.arange(capacity).float()[:, None] / (
            10000**(torch.arange(0, 1024, 2).float()/1024))[None, :]
        self.register_buffer('sin', angles.sin().T[None, :, None, :].contiguous())
        self.register_buffer('cos', angles.cos().T[None, :, None, :].contiguous())
        self.output = nn.Conv2d(1024, capacity, 1, bias=False, device='meta')
        self.output.weight = output_weight

    def forward(self, q):
        a, b = self.project(q).chunk(2, 1)
        rotated = torch.cat([a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1)
        return self.output(rotated)


class LayoutAttention(Attention):
    def __init__(self, source, norm, capacity, relative_shift=False, fused_qkv=False, factor_relative=False):
        super().__init__(source, norm, capacity)
        self.relative_shift = relative_shift
        self.fused_qkv = fused_qkv
        self.factor_relative = factor_relative
        if factor_relative:
            # No lookup survives this formulation. Avoid retaining an unused
            # S-by-S int64 table when authoring long full-context graphs.
            del self.indices
            angles = torch.arange(capacity).float()[:, None] / (
                10000**(torch.arange(0, 1024, 2).float()/1024))[None, :]
            output_weight = nn.Parameter(torch.cat([angles.cos(), angles.sin()], 1)[:, :, None, None])
            self.relative = nn.ModuleList([SinusoidalRelative(
                source.relative_k_proj.weight.detach()[head*128:(head+1)*128],
                capacity, output_weight) for head in range(8)])
        if fused_qkv:
            projections = (self.q, self.k, self.v)
            self.qkv = nn.Conv2d(1024, 3072, 1, bias=False, device='meta')
            self.qkv.weight = nn.Parameter(torch.cat([p.weight for p in projections], 0))
            del self.q, self.k, self.v

    @staticmethod
    def shift(relative):
        # relative is [B, 2*S-1, H, S]. For key k and query q the source
        # relative index is k-q+S-1. In query-major storage its linear index
        # is q*(2*S-2)+S-1+k, so one flat slice and reshape replace gather.
        b, _, h, s = relative.shape
        if s == 1:
            return relative
        flat = relative.permute(0, 2, 3, 1).reshape(b, h, 1, s*(2*s-1))
        shifted = flat[..., s-1:-1].reshape(b, h, s, 2*s-2)[..., :s]
        return shifted.permute(0, 3, 1, 2)

    def forward(self, x, valid):
        n = self.norm(x)
        if self.fused_qkv:
            q, k, v = self.qkv(n).chunk(3, 1)
        else:
            q, k, v = self.q(n), self.k(n), self.v(n)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for i in range(8):
            part = slice(i*128, (i+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            score = torch.matmul(ki.permute(0, 2, 3, 1),
                (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            relative = self.relative[i](qi+self.v_bias[:, part])
            if self.factor_relative:
                pass
            elif self.relative_shift:
                relative = self.shift(relative)
            else:
                indices = self.indices.expand(x.shape[0], -1, x.shape[2], -1)
                relative = torch.gather(relative, 1, indices)
            prob = ((score+relative)*(128**-0.5)+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1, 2),
                prob.transpose(1, 2)).transpose(1, 2))
        return self.out(torch.cat(outputs, 1))


class HeadBatchAttention(Attention):
    """Batch head matmuls using height, retaining separate relative projections."""
    def __init__(self, source, norm, capacity, head_batch):
        super().__init__(source, norm, capacity)
        assert head_batch in (2, 4, 8)
        self.head_batch = head_batch

    def forward(self, x, valid):
        assert x.shape[2] == 1
        batch, _, _, width = x.shape
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for first in range(0, 8, self.head_batch):
            channels = slice(first*128, (first+self.head_batch)*128)
            def heads(y):
                return y.reshape(batch, self.head_batch, 128, width)
            qi = heads(q[:, channels]+self.u[:, channels])
            ki, vi = heads(k[:, channels]), heads(v[:, channels])
            scores = torch.matmul(ki.transpose(2, 3), qi).transpose(1, 2)
            relative = []
            for head in range(first, first+self.head_batch):
                part = slice(head*128, (head+1)*128)
                rel = self.relative[head](q[:, part]+self.v_bias[:, part])
                index = self.indices.expand(batch, -1, -1, -1)
                relative.append(torch.gather(rel, 1, index))
            probabilities = ((scores+torch.cat(relative, 2))*(128**-0.5)+mask).softmax(1)
            output = torch.matmul(vi, probabilities.transpose(1, 2))
            outputs.append(output.reshape(batch, self.head_batch*128, 1, width))
        return self.out(torch.cat(outputs, 1))
