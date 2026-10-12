"""MOSS Audio Tokenizer decoder groups with exact causal cache semantics."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(weight):
    module=nn.Conv2d(weight.shape[1],weight.shape[0],1,bias=False,device='meta')
    module.weight=nn.Parameter(weight.detach().clone()[:,:,None,None])
    return module


class SplitProjection(nn.Module):
    """Shorter channel reductions followed by a balanced sum of partials."""
    def __init__(self,original,channels_per_reduction=256):
        super().__init__()
        weight=original.weight
        output,channels=weight.shape[:2]
        assert channels%channels_per_reduction==0
        self.groups=channels//channels_per_reduction;self.output=output
        self.projection=nn.Conv2d(channels,output*self.groups,1,groups=self.groups,bias=False)
        self.projection.weight=nn.Parameter(torch.cat([weight[:,i*channels_per_reduction:(i+1)*channels_per_reduction]
                                                     for i in range(self.groups)],0))

    def forward(self,x):
        values=self.projection(x).reshape(x.shape[0],self.groups,self.output,x.shape[2],x.shape[3])
        partials=[values[:,i] for i in range(self.groups)]
        while len(partials)>1:
            partials=[partials[i]+partials[i+1] if i+1<len(partials) else partials[i] for i in range(0,len(partials),2)]
        return partials[0]


class Norm(nn.Module):
    def __init__(self,weight,bias,robust=False,fp32=False):
        super().__init__();self.weight=nn.Parameter(weight[None,:,None,None]);self.bias=nn.Parameter(bias[None,:,None,None])
        self.robust=robust
        self.fp32=fp32

    def forward(self,x):
        if self.fp32:
            value=x.float()
            centered=value-value.mean(1,keepdim=True)
            return (centered*torch.rsqrt(centered.square().mean(1,keepdim=True)+1e-5)
                    *self.weight.float()+self.bias.float()).to(x.dtype)
        if self.robust:
            centered=x-x[:,:1]
            bound=centered.abs().amax(1,keepdim=True).clamp_min(1)
            centered=centered*(4/bound)
            def average(value):
                grid=value.reshape(value.shape[0],value.shape[1]//32,32,value.shape[-1])
                partial=(grid/32).sum(2,keepdim=True)
                return (partial/(value.shape[1]//32)).sum(1,keepdim=True)
            centered=centered-average(centered)
            variance=average(centered.square())
            return centered*torch.rsqrt(variance+(.00016/bound)/bound)*self.weight+self.bias
        # Keep epsilon in the normal FP16 range even on padded positions.
        centered=(x-x.mean(1,keepdim=True))*8
        return centered*torch.rsqrt(centered.square().mean(1,keepdim=True)+.00064)*self.weight+self.bias


class Layer(nn.Module):
    def __init__(self,state,prefix,heads,fold_scales=True,robust=False,fp32_norm=False,fp32_attention=False):
        super().__init__();get=lambda key:state[prefix+key]
        self.heads=heads;self.dim=64
        self.norm1=Norm(get('norm1.weight'),get('norm1.bias'),robust,fp32_norm)
        self.norm2=Norm(get('norm2.weight'),get('norm2.bias'),robust,fp32_norm)
        self.fp32_attention=fp32_attention
        weight=get('self_attn.in_projs.0.weight').clone()
        channels=weight.shape[1]
        for section in range(2):
            rows=weight[section*channels:(section+1)*channels].reshape(heads,64,channels)
            weight[section*channels:(section+1)*channels]=torch.cat([rows[:,0::2],rows[:,1::2]],1).reshape(channels,channels)
        self.qkv=conv(weight)
        self.fold_scales=fold_scales
        s1,s2=get('layer_scale_1.scale'),get('layer_scale_2.scale')
        self.register_buffer('scale1',s1[None,:,None,None])
        self.register_buffer('scale2',s2[None,:,None,None])
        self.out=conv(get('self_attn.out_projs.0.weight')*(s1[:,None] if fold_scales else 1))
        self.up=conv(get('linear1.weight'))
        self.down=conv(get('linear2.weight')*(s2[:,None] if fold_scales else 1))

    def forward(self,x,cos,sin,mask,keys,values):
        q,k,v=self.qkv(self.norm1(x)).chunk(3,1)
        def rotate(t):
            t=t.reshape(self.heads,64,1,-1)
            a,b=t.chunk(2,1)
            return t*cos+torch.cat([-b,a],1)*sin
        q,k=rotate(q),rotate(k)
        current_k=k.reshape(1,-1,1,x.shape[-1]);current_v=v
        k=torch.cat([keys,current_k],-1).reshape(self.heads,64,1,-1)
        v=torch.cat([values,v],-1).reshape(self.heads,64,1,-1)
        if self.fp32_attention:q,k,v=q.float(),k.float(),v.float()
        scores=torch.matmul(k.permute(0,2,3,1),(q*.125).transpose(1,2)).transpose(1,2)
        probs=(scores+mask).softmax(1)
        attended=torch.matmul(v.transpose(1,2),probs.transpose(1,2)).transpose(1,2).reshape(1,-1,1,x.shape[-1]).to(x.dtype)
        update=self.out(attended)
        x=x+(update if self.fold_scales else update*self.scale1)
        update=self.down(F.gelu(self.up(self.norm2(x))))
        return x+(update if self.fold_scales else update*self.scale2),current_k,current_v


class Group(nn.Module):
    def __init__(self,state,stage,start,count,heads,fold_scales=True,robust=False,fp32_norm=False,fp32_attention=False):
        super().__init__()
        self.layers=nn.ModuleList([Layer(state,f'decoder.{stage}.transformer.layers.{i}.',heads,fold_scales,robust,fp32_norm,fp32_attention)
                                  for i in range(start,start+count)])
        self.channels=heads*64

    def forward(self,hidden,cos,sin,mask,keys,values):
        new_keys,new_values=[],[]
        for i,layer in enumerate(self.layers):
            hidden,k,v=layer(hidden,cos,sin,mask,keys[:,i*self.channels:(i+1)*self.channels],
                             values[:,i*self.channels:(i+1)*self.channels])
            new_keys.append(k);new_values.append(v)
        return hidden,torch.cat(new_keys,1),torch.cat(new_values,1)
