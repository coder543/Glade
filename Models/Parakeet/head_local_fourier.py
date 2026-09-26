"""Evaluate and project each full-context head before accumulating its output."""
import torch
from torch import nn
from fourier_attention import FourierAttention


class HeadLocalFourierAttention(FourierAttention):
    def __init__(self, source, norm, capacity, head_output_fp16=True):
        super().__init__(source, norm, capacity)
        projections = (self.q, self.k, self.v)
        use_bias = any(projection.bias is not None for projection in projections)
        self.head_qkv, self.head_output = nn.ModuleList(), nn.ModuleList()
        for head in range(8):
            channels = slice(head*128, (head+1)*128)
            qkv = nn.Conv2d(1024, 384, 1, bias=use_bias, device='meta')
            qkv.weight = nn.Parameter(torch.cat(
                [projection.weight.detach()[channels] for projection in projections], 0).contiguous())
            if use_bias:
                qkv.bias = nn.Parameter(torch.cat([
                    projection.bias.detach()[channels] if projection.bias is not None else
                    torch.zeros(128, dtype=projection.weight.dtype, device=projection.weight.device)
                    for projection in projections]))
            self.head_qkv.append(qkv)
            output = nn.Conv2d(128, 1024, 1, bias=False, device='meta')
            output.weight = nn.Parameter(self.out.weight.detach()[:, channels].contiguous())
            # The isolated exporter observes this explicit precision policy.
            # FP16 avoids changing per-row W8 scales when input columns split.
            output.keep_fp16 = head_output_fp16
            self.head_output.append(output)
        self.register_buffer('output_bias', None if self.out.bias is None else
            self.out.bias.detach().clone()[None, :, None, None])
        del self.q, self.k, self.v, self.out

    def forward(self, x, valid):
        n = self.norm(x)
        mask = (1-valid.transpose(1, 3)) * -40000
        accumulated = None
        for head in range(8):
            q, k, v = self.head_qkv[head](n).chunk(3, 1)
            channels = slice(head*128, (head+1)*128)
            content = torch.matmul(k.permute(0, 2, 3, 1),
                (q+self.u[:, channels]).transpose(1, 2)).transpose(1, 2)
            relative = self.relative[head](q+self.v_bias[:, channels])
            probability = ((content+relative)*(128**-0.5)+mask).softmax(1)
            features = torch.matmul(v.transpose(1, 2), probability.transpose(1, 2)).transpose(1, 2)
            projected = self.head_output[head](features)
            accumulated = projected if accumulated is None else accumulated+projected
        return accumulated if self.output_bias is None else accumulated+self.output_bias
