"""Exact projection matrices supplied through public Core AI tensor inputs."""
import torch
from torch import nn


class MatmulProjection(nn.Module):
    def __init__(self,source):
        super().__init__()
        assert source.kernel_size == (1,1) and source.groups == 1
        self.weight=nn.Parameter(source.weight.detach()[:,:,0,0][None,None].contiguous())
        self.bias=nn.Parameter(source.bias.detach()[None,:,None,None]) if source.bias is not None else None

    def forward(self,x):
        y=torch.matmul(self.weight,x.transpose(1,2)).transpose(1,2)
        return y+self.bias if self.bias is not None else y


class ExternalEncoder(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder
        self.weight_names=[]
        for name,child in list(encoder.named_modules()):
            if not name.startswith('blocks.') or not isinstance(child,nn.Conv2d): continue
            if child.kernel_size != (1,1): continue
            if '.relative.' in name and not name.endswith('.project'): continue
            parent,_,leaf=name.rpartition('.')
            setattr(encoder.get_submodule(parent),leaf,MatmulProjection(child))
            self.weight_names.append(name+'.weight')

    def inputs(self):
        params=dict(self.encoder.named_parameters())
        return tuple(params[name].detach() for name in self.weight_names)

    def forward(self,hidden,valid,*weights):
        return torch.func.functional_call(self.encoder,dict(zip(self.weight_names,weights)),(hidden,valid))
