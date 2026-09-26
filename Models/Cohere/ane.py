"""Cohere-specific channels-first encoder, with exact finite relative attention.

Uses the complete learned position table; no context, heads or Fourier terms
are removed. Reuses only dimension-independent Conformer operations.
"""
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Models.Parakeet.ane import Norm, FeedForward, Convolution, linear


class Relative(nn.Module):
    def __init__(self, table, capacity, output_weight, sine, cosine):
        super().__init__()
        period, width = table.shape
        indices = torch.arange(period)
        offsets = torch.where(indices < capacity, indices, indices-period)
        spectrum = torch.fft.rfft(table[capacity-1-offsets].double(), dim=0)/period
        a, b = -2*spectrum.imag, 2*spectrum.real
        b[0] *= .5
        self.project = nn.Conv2d(width, 2*capacity, 1, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat([a,b]).float()[:,:,None,None].contiguous())
        self.output = nn.Conv2d(2*capacity, capacity, 1, bias=False, device='meta')
        self.output.weight = output_weight
        self.register_buffer('sine', sine)
        self.register_buffer('cosine', cosine)

    def forward(self, q):
        a,b = self.project(q).chunk(2,1)
        return self.output(torch.cat([a*self.sine+b*self.cosine,b*self.sine-a*self.cosine],1))


class Attention(nn.Module):
    def __init__(self, source, norm, capacity):
        super().__init__()
        self.norm = Norm(norm)
        self.q,self.k,self.v,self.out = [linear(x) for x in
            (source.q_proj,source.k_proj,source.v_proj,source.o_proj)]
        self.register_buffer('u',source.bias_u.detach().reshape(1,1280,1,1))
        self.register_buffer('v_bias',source.bias_v.detach().reshape(1,1280,1,1))
        offset = torch.arange(capacity-1,-capacity,-1).float()[:,None]
        angle = offset*(1/(10000**(torch.arange(0,1280,2).float()/1280)))[None,:]
        table = F.linear(torch.stack([angle.sin(),angle.cos()],-1).flatten(1),source.relative_k_proj.weight.detach())
        angle = torch.arange(capacity).double()[:,None]*torch.arange(capacity).double()[None,:]*(2*math.pi/(2*capacity-1))
        sine,cosine = [f().T.float()[None,:,None,:].contiguous() for f in (angle.sin,angle.cos)]
        output_weight = nn.Parameter(torch.cat([angle.cos(),angle.sin()],1).float()[:,:,None,None].contiguous())
        self.relative = nn.ModuleList([Relative(t,capacity,output_weight,sine,cosine) for t in table.split(160,-1)])

    def forward(self,x,valid):
        n = self.norm(x)
        q,k,v = self.q(n),self.k(n),self.v(n)
        mask = (1-valid.transpose(1,3))*(-40000)
        outputs = []
        for i in range(8):
            part = slice(i*160,(i+1)*160)
            qi,ki,vi = q[:,part],k[:,part],v[:,part]
            score = torch.matmul(ki.permute(0,2,3,1),(qi+self.u[:,part]).transpose(1,2)).transpose(1,2)
            score = score+self.relative[i](qi+self.v_bias[:,part])
            prob = (score*(160**-.5)+mask).softmax(1)
            outputs.append(torch.matmul(vi.transpose(1,2),prob.transpose(1,2)).transpose(1,2))
        return self.out(torch.cat(outputs,1))


class Encoder(nn.Module):
    def __init__(self, sources, capacity, projection=None):
        super().__init__()
        self.blocks = nn.ModuleList()
        for source in sources:
            block = nn.ModuleDict(dict(ff1=FeedForward(source.feed_forward1,source.norm_feed_forward1),
                attention=Attention(source.self_attn,source.norm_self_att,capacity),
                conv=Convolution(source.conv,source.norm_conv),
                ff2=FeedForward(source.feed_forward2,source.norm_feed_forward2),norm=Norm(source.norm_out)))
            self.blocks.append(block)
        self.project = linear(projection) if projection is not None else nn.Identity()

    def forward(self,hidden,valid):
        for b in self.blocks:
            hidden = hidden+.5*b['ff1'](hidden)
            hidden = hidden+b['attention'](hidden,valid)
            hidden = hidden+b['conv'](hidden,valid)
            hidden = b['norm'](hidden+.5*b['ff2'](hidden))
        return self.project(hidden)


class Subsampling(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.layers = source.layers
        self.project = linear(source.linear)

    def forward(self, mel, mask1, mask2, mask3):
        x = mel.transpose(2,3)
        masks,index = (mask1,mask2,mask3),-1
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer,nn.Conv2d):
                if layer.stride[0] == 2: index += 1
                x = x*masks[index]
        return self.project(x.permute(0,1,3,2).reshape(1,4096,1,-1))


def compress(module,inputs,precision):
    if precision == 'fp16': return module.half().eval()
    from coreai_opt.quantization import Quantizer,QuantizerConfig,ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
    for name,child in module.named_modules():
        if isinstance(child,nn.Conv2d) and ('.relative' in name or name.endswith('.conv.down')):
            config.set_module_name(name,None)
    q = Quantizer(module,config)
    q.prepare(tuple(inputs.values())).half()
    return q.finalize().half()
