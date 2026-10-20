"""Pocket-specific GPU Linear/SDPA layout with unchanged explicit cache I/O."""
import torch
from torch import nn
from torch.nn import functional as F
from graphs import FlowHead

def linear(source):
    module=nn.Linear(source.in_features,source.out_features,bias=source.bias is not None,device='meta')
    module.weight=nn.Parameter(source.weight.detach())
    if source.bias is not None:module.bias=nn.Parameter(source.bias.detach())
    return module

class Norm(nn.Module):
    def __init__(self,source):
        super().__init__();self.eps=source.eps
        self.weight=nn.Parameter(source.weight.detach());self.bias=nn.Parameter(source.bias.detach())
    def forward(self,x):
        return F.layer_norm(x.float(),[x.shape[-1]],self.weight.float(),self.bias.float(),self.eps).to(x.dtype)

class Block(nn.Module):
    def __init__(self,source):
        super().__init__();self.qkv=linear(source.self_attn.in_proj);self.out=linear(source.self_attn.out_proj)
        self.up=linear(source.linear1);self.down=linear(source.linear2)
        self.norm1=Norm(source.norm1);self.norm2=Norm(source.norm2)
        self.width=source.self_attn.embed_dim;self.attention_width=source.self_attn.attn_dim
        self.heads=source.self_attn.num_heads;self.kv_heads=source.self_attn.num_kv_heads
        self.dim=source.self_attn.dim_per_head
        self.register_buffer("scale1",source.layer_scale_1.scale.detach() if hasattr(source.layer_scale_1,"scale") else torch.ones(1))
        self.register_buffer("scale2",source.layer_scale_2.scale.detach() if hasattr(source.layer_scale_2,"scale") else torch.ones(1))
    def forward(self,x,cos,sin,mask,keys,values):
        batch,count,_=x.shape
        q,k,v=self.qkv(self.norm1(x)).split([self.attention_width,self.kv_heads*self.dim,self.kv_heads*self.dim],-1)
        q=q.reshape(batch,count,self.heads,self.dim).transpose(1,2)
        k=k.reshape(batch,count,self.kv_heads,self.dim).transpose(1,2)
        v=v.reshape(batch,count,self.kv_heads,self.dim).transpose(1,2)
        def rotate(y):
            paired=y.reshape(batch,y.shape[1],count,self.dim//2,2);r,i=paired[...,0],paired[...,1]
            return torch.stack([r*cos-i*sin,r*sin+i*cos],-1).reshape(batch,y.shape[1],count,self.dim)
        q,k=rotate(q),rotate(k)
        all_k=torch.cat([keys,k],2);all_v=torch.cat([values,v],2)
        if self.kv_heads != self.heads:
            # Explicit sharing avoids ambiguous grouping when Core AI lowers
            # repeated K/V operands to MPSGraph SDPA.
            result=torch.cat([F.scaled_dot_product_attention(q[:,h:h+1],
                all_k[:,h//(self.heads//self.kv_heads):h//(self.heads//self.kv_heads)+1],
                all_v[:,h//(self.heads//self.kv_heads):h//(self.heads//self.kv_heads)+1],attn_mask=mask)
                for h in range(self.heads)],dim=1)
        else:
            result=F.scaled_dot_product_attention(q,all_k,all_v,attn_mask=mask)
        x=x+self.out(result.transpose(1,2).reshape(batch,count,self.attention_width))*self.scale1
        x=x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))*self.scale2
        return x,k,v

class LanguageModel(nn.Module):
    def __init__(self,source):
        super().__init__();self.layers=nn.ModuleList([Block(x) for x in source.transformer.layers])
        self.norm=Norm(source.out_norm);self.flow=FlowHead(source.flow_net,source.flow_type);self.eos=linear(source.out_eos);self.prefill=True;self.z=linear(source.z_proj) if source.z_proj is not None else nn.Identity()
    def forward(self,hidden,cos,sin,mask,keys,values,noise):
        x=hidden[:, :, 0].transpose(1,2);ks,vs=[],[]
        for i,layer in enumerate(self.layers):
            x,k,v=layer(x,cos,sin,mask,keys[i:i+1],values[i:i+1]);ks.append(k);vs.append(v)
        x=self.z(self.norm(x));condition=x.transpose(1,2).unsqueeze(2)
        result=condition if self.prefill else self.flow(condition,noise)
        eos=self.eos(x).transpose(1,2).unsqueeze(2)
        return result,eos,torch.cat(ks,0),torch.cat(vs,0)
