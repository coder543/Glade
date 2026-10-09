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
    def forward(self,x,cos,sin,mask,keys,values):
        batch,count,_=x.shape
        packed=self.qkv(self.norm1(x)).reshape(batch,count,3,16,64)
        q,k,v=[packed[:,:,i].transpose(1,2) for i in range(3)]
        def rotate(y):
            paired=y.reshape(batch,16,count,32,2);r,i=paired[...,0],paired[...,1]
            return torch.stack([r*cos-i*sin,r*sin+i*cos],-1).reshape(batch,16,count,64)
        q,k=rotate(q),rotate(k)
        result=F.scaled_dot_product_attention(q,torch.cat([keys,k],2),torch.cat([values,v],2),attn_mask=mask)
        x=x+self.out(result.transpose(1,2).reshape(batch,count,1024))
        x=x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))
        return x,k,v

class LanguageModel(nn.Module):
    def __init__(self,source):
        super().__init__();self.layers=nn.ModuleList([Block(x) for x in source.transformer.layers])
        self.norm=Norm(source.out_norm);self.flow=FlowHead(source.flow_net);self.eos=linear(source.out_eos);self.prefill=True
    def forward(self,hidden,cos,sin,mask,keys,values,noise):
        x=hidden[:, :, 0].transpose(1,2);ks,vs=[],[]
        for i,layer in enumerate(self.layers):
            x,k,v=layer(x,cos,sin,mask,keys[i:i+1],values[i:i+1]);ks.append(k);vs.append(v)
        x=self.norm(x);condition=x.transpose(1,2).unsqueeze(2)
        result=condition if self.prefill else self.flow(condition,noise)
        eos=self.eos(x).transpose(1,2).unsqueeze(2)
        return result,eos,torch.cat(ks,0),torch.cat(vs,0)
