"""MOSS-specific GPU decoder layout: Linear, fused QKV and public SDPA."""
import torch
from torch import nn
from torch.nn import functional as F


def linear(source,scale=1):
    result=nn.Linear(source.in_features,source.out_features,bias=False,device='meta')
    result.weight=nn.Parameter(source.weight.detach().clone()*scale)
    return result


class RMSNorm(nn.Module):
    def __init__(self,source,residual_scale=1):
        super().__init__();self.weight=nn.Parameter(source.weight.detach().clone())
        self.epsilon=source.variance_epsilon/(residual_scale**2)

    def forward(self,x):
        y=x.float()
        return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.epsilon)).to(x.dtype)*self.weight


class Decode(nn.Module):
    def __init__(self,source,residual_scale=8):
        super().__init__()
        a,m=source.self_attn,source.mlp
        self.heads=a.q_proj.out_features//a.head_dim
        self.kv_heads=a.k_proj.out_features//a.head_dim
        self.dim=a.head_dim
        self.norm1,self.norm2=RMSNorm(source.input_layernorm,residual_scale),RMSNorm(source.post_attention_layernorm,residual_scale)
        self.qkv=nn.Linear(a.q_proj.in_features,a.q_proj.out_features+a.k_proj.out_features+a.v_proj.out_features,bias=False,device='meta')
        self.qkv.weight=nn.Parameter(torch.cat([a.q_proj.weight,a.k_proj.weight,a.v_proj.weight]).detach().clone())
        self.out=linear(a.o_proj,1/residual_scale)
        self.up,self.gate,self.down=linear(m.up_proj),linear(m.gate_proj),linear(m.down_proj,256/residual_scale)
        self.register_buffer('qk_weight',torch.cat([a.q_norm.weight[None].repeat(self.heads,1),
            a.k_norm.weight[None].repeat(self.kv_heads,1)]).detach().clone())
        self.epsilon=a.q_norm.variance_epsilon

    def forward(self,hidden,cos,sin,mask,keys,values):
        batch = hidden.shape[0]
        hidden=hidden[:,:,0].transpose(1,2)
        qkv=self.qkv(self.norm1(hidden)).reshape(batch,1,self.heads+2*self.kv_heads,self.dim).transpose(1,2)
        qk=qkv[:,:self.heads+self.kv_heads].float()
        qk=(qk*torch.rsqrt(qk.square().mean(-1,keepdim=True)+self.epsilon)).to(hidden.dtype)
        qk=qk*self.qk_weight[None,:,None]
        first,second=qk.chunk(2,-1)
        cos,sin=[x[:,:,0].transpose(1,2)[:,None] for x in [cos,sin]]
        qk=qk*cos+torch.cat([-second,first],-1)*sin
        q,k,v=qk[:,:self.heads],qk[:,self.heads:],qkv[:,self.heads+self.kv_heads:]
        keys,values=[x.reshape(batch,self.kv_heads,self.dim,-1).transpose(2,3) for x in [keys,values]]
        mask=mask[:, :, 0, 0][:,None,None]
        attended=F.scaled_dot_product_attention(q,torch.cat([keys,k],2),torch.cat([values,v],2),attn_mask=mask,enable_gqa=True)
        hidden=hidden+self.out(attended.transpose(1,2).reshape(batch,1,-1))
        n=self.norm2(hidden)
        hidden=hidden+self.down(F.silu(self.gate(n))*(self.up(n)/256))
        return (hidden.transpose(1,2).unsqueeze(2),
                k.transpose(2,3).reshape(batch,self.kv_heads*self.dim,1,1),
                v.transpose(2,3).reshape(batch,self.kv_heads*self.dim,1,1))
