"""Nano GPT blocks with bounded causal KV inputs and original model math."""
from pathlib import Path
import sys
import math
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MOSS'))
from codec_graphs import Norm,SplitProjection


class NanoNorm(nn.Module):
    """Original LayerNorm, rescaled by two with the same effective epsilon."""
    def __init__(self,weight,bias):
        super().__init__()
        self.weight=nn.Parameter(weight[None,:,None,None].clone())
        self.bias=nn.Parameter(bias[None,:,None,None].clone())
    def forward(self,x):
        centered=(x-x.mean(1,keepdim=True))*2
        return centered*torch.rsqrt(centered.square().mean(1,keepdim=True)+.00004)*self.weight+self.bias


class Dense(nn.Module):
    def __init__(self,weight,bias=None,reorder=False):
        super().__init__()
        if reorder:
            width=weight.shape[1]
            weight=weight.clone()
            bias=bias.clone()
            for section in range(2):
                start=section*width
                rows=weight[start:start+width].reshape(12,64,width)
                weight[start:start+width]=torch.cat([rows[:,0::2],rows[:,1::2]],1).reshape(width,width)
                values=bias[start:start+width].reshape(12,64)
                bias[start:start+width]=torch.cat([values[:,0::2],values[:,1::2]],1).reshape(width)
        conv=nn.Conv2d(weight.shape[1],weight.shape[0],1,bias=False)
        conv.weight=nn.Parameter(weight[:,:,None,None].clone())
        self.projection=SplitProjection(conv)
        self.bias=nn.Parameter(bias[None,:,None,None].clone()) if bias is not None else None
    def forward(self,x):
        value=self.projection(x)
        return value if self.bias is None else value+self.bias


class Block(nn.Module):
    def __init__(self,state,prefix,norm):
        super().__init__()
        get=lambda name:state[prefix+name]
        self.norm1=norm(get('ln_1.weight'),get('ln_1.bias'))
        self.norm2=norm(get('ln_2.weight'),get('ln_2.bias'))
        self.qkv=Dense(get('attn.c_attn.weight'),get('attn.c_attn.bias'),True)
        self.out=Dense(get('attn.c_proj.weight'),get('attn.c_proj.bias'))
        self.up=Dense(get('mlp.fc_in.weight'),get('mlp.fc_in.bias'))
        self.down=Dense(get('mlp.fc_out.weight'),get('mlp.fc_out.bias'))
    def forward(self,x,cos,sin,mask,keys,values):
        q,k,v=self.qkv(self.norm1(x)).chunk(3,1)
        def rotate(value):
            value=value.reshape(12,64,1,-1)
            a,b=value.chunk(2,1)
            return value*cos+torch.cat([-b,a],1)*sin
        q,k=rotate(q),rotate(k)
        current_k=k.reshape(1,768,1,-1)
        k=torch.cat([keys,current_k],-1).reshape(12,64,1,-1)
        all_v=torch.cat([values,v],-1).reshape(12,64,1,-1)
        scores=torch.matmul(k.permute(0,2,3,1),(q*.125).transpose(1,2)).transpose(1,2)
        probabilities=(scores+mask).softmax(1)
        attended=torch.matmul(all_v.transpose(1,2),probabilities.transpose(1,2)).transpose(1,2).reshape(1,768,1,-1)
        x=x+self.out(attended)
        h=self.up(self.norm2(x))
        h=.5*h*(1+torch.tanh(math.sqrt(2/math.pi)*(h+.044715*h*h*h)))
        return x+self.down(h),current_k,v


class Transformer(nn.Module):
    def __init__(self,state,prefix,count):
        super().__init__()
        norm=NanoNorm if prefix=='transformer' else Norm
        self.layers=nn.ModuleList([Block(state,f'{prefix}.h.{i}.',norm) for i in range(count)])
        self.norm=norm(state[prefix+'.ln_f.weight'],state[prefix+'.ln_f.bias'])
    def forward(self,hidden,cos,sin,mask,keys,values):
        new_k,new_v=[],[]
        for i,layer in enumerate(self.layers):
            hidden,k,v=layer(hidden,cos,sin,mask,keys[:,i*768:(i+1)*768],values[:,i*768:(i+1)*768])
            new_k.append(k);new_v.append(v)
        return self.norm(hidden),torch.cat(new_k,1),torch.cat(new_v,1)
