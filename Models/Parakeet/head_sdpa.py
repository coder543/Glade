"""One public native SDPA composite per head, with complete Fourier bias."""
import torch
from torch.nn import functional as F
from fourier_attention import FourierAttention


class PerHeadSDPAFourierAttention(FourierAttention):
    def forward(self, x, valid):
        normalized = self.norm(x)
        q, k, v = self.q(normalized), self.k(normalized), self.v(normalized)
        # H lanes become independent singleton-head dimensions for B1. For
        # the intended probe B=H=1, every composite sees [1,1,S,128].
        mask = (1-valid.permute(0, 2, 1, 3))*(-40000)
        outputs = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            relative = self.relative[head](q[:, part]+self.v_bias[:, part])
            # Existing relative scores are [B,key,H,query]. Native SDPA expects
            # [B,H,query,key]. Scale relative scores once; SDPA scales content.
            bias = relative.permute(0, 2, 3, 1)*(128**-0.5)+mask
            qi = (q[:, part]+self.u[:, part]).permute(0, 2, 3, 1)
            ki, vi = k[:, part].permute(0, 2, 3, 1), v[:, part].permute(0, 2, 3, 1)
            output = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=bias,
                dropout_p=0.0, is_causal=False, scale=128**-0.5)
            outputs.append(output.permute(0, 3, 1, 2))
        return self.out(torch.cat(outputs, 1))
