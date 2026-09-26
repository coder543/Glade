"""Exact content-plus-relative scoring through one wider per-head matmul."""
import torch
from torch import nn
from fourier_attention import FourierAttention


class MergedFourierAttention(FourierAttention):
    def __init__(self, source, norm, capacity, fused_qkv=False, merge_scores=True):
        super().__init__(source, norm, capacity)
        self.merge_scores = merge_scores
        self.fused_qkv = fused_qkv
        # The constant Fourier output projection becomes additional key rows.
        # At S=192, 128 content +384 positional rows form a512-channel matmul.
        basis = self.relative[0].output.weight.detach()[:, :, 0, 0].T
        self.register_buffer('key_basis', basis[None, :, None, :].contiguous())
        if fused_qkv:
            projections = (self.q, self.k, self.v)
            assert all(projection.bias is None for projection in projections)
            self.qkv = nn.Conv2d(1024, 3072, 1, bias=False, device='meta')
            self.qkv.weight = nn.Parameter(torch.cat([projection.weight for projection in projections], 0))
            del self.q, self.k, self.v

    def forward(self, x, valid):
        if not self.merge_scores:
            return super().forward(x, valid)
        n = self.norm(x)
        if self.fused_qkv:
            q, k, v = self.qkv(n).chunk(3, 1)
        else:
            q, k, v = self.q(n), self.k(n), self.v(n)
        mask = (1-valid.transpose(1, 3)) * -40000
        basis = self.key_basis.expand(x.shape[0], -1, x.shape[2], -1)
        outputs = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            qi, ki, vi = q[:, part], k[:, part], v[:, part]
            relative = self.relative[head]
            a, b = relative.project(qi+self.v_bias[:, part]).chunk(2, 1)
            rotated = torch.cat([a*relative.sin+b*relative.cos,
                b*relative.sin-a*relative.cos], 1)
            extended_query = torch.cat([qi+self.u[:, part], rotated], 1)
            extended_key = torch.cat([ki, basis], 1)
            score = torch.matmul(extended_key.permute(0, 2, 3, 1),
                extended_query.transpose(1, 2)).transpose(1, 2)
            prob = (score*(128**-0.5)+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1, 2),
                prob.transpose(1, 2)).transpose(1, 2))
        return self.out(torch.cat(outputs, 1))
