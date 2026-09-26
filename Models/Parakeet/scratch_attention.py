"""Head-local attention authoring for a provisional 2 MiB scratchpad budget.

This bounds an explicitly listed working set, not actual compiler allocation.
The compiler may reorder operations, introduce copies, or stream weight tiles.
"""
import torch
from torch import nn
from ane import Attention


class HeadLocalAttention(Attention):
    def __init__(self, source, norm, capacity, query_tile=0, head_group=1, out_chunk=0, separate_qkv=False):
        super().__init__(source, norm, capacity, query_tile)
        assert head_group in [1, 2, 4, 8]
        self.head_group = head_group
        self.separate_qkv = separate_qkv
        self.out_chunk = out_chunk
        self.qkv_groups = nn.ModuleList()
        for first in range(0, 1024, head_group*128):
            last = first+head_group*128
            projections = [self.q,self.k,self.v]
            groups = [[p] for p in projections] if separate_qkv else [projections]
            for group in groups:
                conv = nn.Conv2d(1024, len(group)*head_group*128, 1, bias=False, device='meta')
                conv.weight = nn.Parameter(torch.cat([p.weight[first:last] for p in group],0).contiguous())
                self.qkv_groups.append(conv)
        del self.q, self.k, self.v
        self.out_groups = nn.ModuleList()
        if out_chunk:
            assert 1024 % out_chunk == 0
            for first in range(0,1024,out_chunk):
                conv = nn.Conv2d(1024,out_chunk,1,bias=False,device='meta')
                conv.weight = nn.Parameter(self.out.weight[first:first+out_chunk].contiguous())
                self.out_groups.append(conv)
            del self.out

    def forward(self, x, valid):
        n = self.norm(x)
        mask = (1-valid.transpose(1,3))*(-40000)
        heads = []
        for group in range(8//self.head_group):
            if self.separate_qkv:
                q,k,v = [self.qkv_groups[group*3+j](n) for j in range(3)]
            else:
                q,k,v = self.qkv_groups[group](n).chunk(3,1)
            for local in range(self.head_group):
                head = group*self.head_group+local
                part = slice(local*128,(local+1)*128)
                bias_part = slice(head*128,(head+1)*128)
                ki, vi = k[:,part], v[:,part]
                queries = []
                for first in range(0,x.shape[-1],self.query_tile):
                    last = min(x.shape[-1],first+self.query_tile)
                    qi = q[:,part,:,first:last]
                    scores = torch.matmul(ki.permute(0,2,3,1),
                        (qi+self.u[:,bias_part]).transpose(1,2)).transpose(1,2)
                    indices = self.indices[...,first:last].expand(x.shape[0],-1,x.shape[2],-1)
                    relative = torch.gather(self.relative[head](qi+self.v_bias[:,bias_part]),1,indices)
                    probabilities = ((scores+relative)*(128**-0.5)+mask).softmax(1)
                    queries.append(torch.matmul(vi.transpose(1,2), probabilities.transpose(1,2)).transpose(1,2))
                heads.append(torch.cat(queries,-1))
        combined = torch.cat(heads,1)
        if self.out_chunk:
            return torch.cat([project(combined) for project in self.out_groups],1)
        return self.out(combined)


def estimate(capacity, query_tile, head_group, out_chunk=0, separate_qkv=False):
    """Conservative attention-region buffers, including residual and weight tiles.

    Projection epilogues are separately reported: a compiler may need to tile
    those too. Constants and buffers are logical sizes; no residency guarantee.
    """
    s, q, d, h = capacity, query_tile or capacity, 128, 1024
    parts = dict(
        residual_input=2*h*s,
        normalized_input=2*h*s,
        retained_head_outputs=2*h*s,
        group_qkv=2*3*head_group*d*s,
        biased_query_copies=2*2*d*q,
        content_scores=2*s*q,
        relative_projection=2*(2*s-1)*q,
        gathered_relative_scores=2*s*q,
        combined_logits=2*s*q,
        probabilities=2*s*q,
        current_head_output=2*d*q,
        # coreai-torch replace_gather explicitly lowers indices to int32.
        # Budget the entire shared table, not just the active query slice.
        relative_indices_int32=4*s*s,
        norm_and_query_bias_constants=8*h,
        mask=2*s,
        softmax_row_state=2*3*q,
        group_qkv_weights_w8=3*head_group*d*h,
        relative_weights_fp16=2*(2*s-1)*d,
        quantization_scales=2*3*head_group*d)
    # Stage-local liveness: projection weights need not remain in scratch when
    # attention begins. Include both compressed and expanded weights during a
    # projection as a conservative additional case.
    active_projection_weights = head_group*d*h*(1 if separate_qkv else 3)
    projection = 2*h*s*2 + 2*(8-head_group)*d*s + 2*3*head_group*d*s + 3*active_projection_weights
    attention = sum(parts.values())-parts['group_qkv_weights_w8']-parts['quantization_scales']
    rows = out_chunk or h
    output = 2*h*s*4 + 3*rows*h + 2*rows
    phases = dict(qkv_projection_including_compressed_and_fp16_weights=projection,
                  attention_including_relative_weights=attention,
                  output_projection_including_concat_copies_and_compressed_and_fp16_weights=output)
    return dict(assumed_budget_bytes=2*1024**2, attention_working_set_bytes=sum(parts.values()),
        listed_buffers=parts, within_assumed_budget=sum(parts.values()) <= 2*1024**2,
        phase_working_sets=phases, phase_peak_bytes=max(phases.values()),
        phase_budget_pass=max(phases.values()) <= 2*1024**2,
        phase_assumptions='QKV weights can be evicted after projection; normalized input is dead during output projection; four full-width activation buffers budgeted in output projection. Includes compressed plus FP16 expanded active projection weights.',
        limitation='Logical working-set estimate, not measured SRAM residency or a bound on compiler-generated scratch.')
