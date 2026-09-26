"""Fused cached Transformer step, suitable for public Core AI ANE/GPU trials."""
import torch
from torch import nn
from torch.nn import functional as F
from ane import Norm,linear

class CrossProjection(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.key=nn.ModuleList([linear(b.encoder_attn.k_proj) for b in model.model.decoder.layers])
        self.value=nn.ModuleList([linear(b.encoder_attn.v_proj) for b in model.model.decoder.layers])
    def forward(self,encoded):
        return torch.cat([p(encoded) for p in self.key],1),torch.cat([p(encoded) for p in self.value],1)

class DecoderLayer(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.n1,self.n2,self.n3=[Norm(x) for x in (source.input_layernorm,source.post_attention_layernorm,source.final_layernorm)]
        self.q,self.k,self.v,self.out=[linear(x) for x in (source.self_attn.q_proj,source.self_attn.k_proj,source.self_attn.v_proj,source.self_attn.o_proj)]
        self.crossq,self.crossout=[linear(x) for x in (source.encoder_attn.q_proj,source.encoder_attn.o_proj)]
        self.up,self.down=linear(source.mlp.fc1),linear(source.mlp.fc2)
    def attend(self,q,k,v,mask):
        outputs=[]
        for h in range(8):
            p=slice(h*128,(h+1)*128)
            score=torch.matmul(k[:,p].permute(0,2,3,1),q[:,p].permute(0,3,1,2)).permute(0,2,3,1)
            prob=(score*(128**-.5)+mask).softmax(1)
            outputs.append(torch.matmul(v[:,p].permute(0,2,1,3),prob.permute(0,3,1,2)).permute(0,2,3,1))
        return torch.cat(outputs,1)
    def forward(self,x,key,value,cross_key,cross_value,write,self_mask,cross_mask):
        n=self.n1(x)
        key=key*(1-write)+self.k(n).transpose(2,3)*write
        value=value*(1-write)+self.v(n).transpose(2,3)*write
        x=x+self.out(self.attend(self.q(n),key,value,self_mask))
        x=x+self.crossout(self.attend(self.crossq(self.n2(x)),cross_key,cross_value,cross_mask))
        return x+self.down(F.relu(self.up(self.n3(x)))),key,value

class DecoderStep(nn.Module):
    def __init__(self,model):
        super().__init__()
        source=model.model.decoder
        self.embedding_norm=Norm(source.embedding_layernorm)
        self.layers=nn.ModuleList([DecoderLayer(b) for b in source.layers])
        self.norm=Norm(source.norm)
        self.head=nn.ModuleList()
        for first in range(0,16384,2048):
            c=nn.Conv2d(1024,2048,1,device='meta')
            c.weight=nn.Parameter(model.proj_out.weight.detach()[first:first+2048,:,None,None])
            c.bias=nn.Parameter(model.proj_out.bias.detach()[first:first+2048])
            self.head.append(c)
        self.register_buffer('indices',torch.arange(2048).float()[None,:,None,None])
    def forward(self,embedding,keys,values,cross_keys,cross_values,write,self_mask,cross_mask):
        x=self.embedding_norm(embedding)
        ks,vs=[],[]
        for i,layer in enumerate(self.layers):
            p=slice(i*1024,(i+1)*1024)
            x,k,v=layer(x,keys[:,p],values[:,p],cross_keys[:,p],cross_values[:,p],write,self_mask,cross_mask)
            ks.append(k); vs.append(v)
        x=self.norm(x)
        scores,ids=[],[]
        for head in self.head:
            logits=head(x); maximum=logits.amax(1,keepdim=True)
            index=torch.where(logits==maximum,self.indices,2048.).amin(1,keepdim=True)
            scores.append(maximum); ids.append(index)
        return torch.cat(ks,1),torch.cat(vs,1),torch.cat(scores+ids,1)
