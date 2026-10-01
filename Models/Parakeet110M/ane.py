"""512-wide full-context FastConformer, sharing one encoder between two heads."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from Parakeet.ane import Norm, FeedForward, Convolution, linear


class Relative(nn.Module):
    def __init__(self,table,capacity,output,sine,cosine):
        super().__init__()
        period=2*capacity-1
        index=torch.arange(period)
        offset=torch.where(index<capacity,index,index-period)
        spectrum=torch.fft.rfft(table[capacity-1-offset].double(),dim=0)/period
        cosine_weight=2*spectrum.real; cosine_weight[0]*=.5
        self.project=nn.Conv2d(64,2*capacity,1,bias=False,device='meta')
        self.project.weight=nn.Parameter(torch.cat([-2*spectrum.imag,cosine_weight],0).float()[:,:,None,None].contiguous())
        self.output=nn.Conv2d(2*capacity,capacity,1,bias=False,device='meta')
        self.output.weight=output
        self.register_buffer('sin',sine); self.register_buffer('cos',cosine)
    def forward(self,x):
        a,b=self.project(x).chunk(2,1)
        return self.output(torch.cat([a*self.sin+b*self.cos,b*self.sin-a*self.cos],1))


class SinusoidalRelative(nn.Module):
    """Exact original 256-frequency basis, whose width does not grow with S."""
    def __init__(self, weight, capacity, output, sine, cosine):
        super().__init__()
        self.project = nn.Conv2d(64, 512, 1, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat([weight[:, 0::2].T, weight[:, 1::2].T], 0)
            .contiguous()[:, :, None, None])
        self.output = nn.Conv2d(512, capacity, 1, bias=False, device='meta')
        self.output.weight = output
        self.register_buffer('sin', sine)
        self.register_buffer('cos', cosine)

    def forward(self, x):
        a, b = self.project(x).chunk(2, 1)
        return self.output(torch.cat([a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1))


class Attention(nn.Module):
    def __init__(self,source,norm,capacity,relative_attention='full-fourier'):
        super().__init__()
        self.norm=Norm(norm)
        self.q,self.k,self.v,self.out=[linear(x) for x in (source.q_proj,source.k_proj,source.v_proj,source.o_proj)]
        self.register_buffer('u',source.bias_u.detach().reshape(1,512,1,1))
        self.register_buffer('v_bias',source.bias_v.detach().reshape(1,512,1,1))
        assert relative_attention in ['full-fourier', 'sinusoidal']
        if relative_attention == 'sinusoidal':
            angles = torch.arange(capacity).float()[:, None] / (
                10000**(torch.arange(0, 512, 2).float()/512))[None, :]
            output = nn.Parameter(torch.cat([angles.cos(), angles.sin()], 1).contiguous()[:, :, None, None])
            sine = angles.sin().T[None, :, None, :].contiguous()
            cosine = angles.cos().T[None, :, None, :].contiguous()
            self.relative = nn.ModuleList([SinusoidalRelative(weight, capacity, output, sine, cosine)
                for weight in source.relative_k_proj.weight.detach().split(64, 0)])
            return
        pos=torch.arange(capacity-1,-capacity,-1).float()[:,None]
        angle=pos/(10000**(torch.arange(0,512,2).float()/512))[None,:]
        table=F.linear(torch.stack([angle.sin(),angle.cos()],-1).flatten(1),source.relative_k_proj.weight.detach())
        phase=torch.arange(capacity).double()[:,None]*torch.arange(capacity).double()[None,:]*(2*math.pi/(2*capacity-1))
        output=nn.Parameter(torch.cat([phase.cos(),phase.sin()],1).float()[:,:,None,None].contiguous())
        sine=phase.sin().T.float()[None,:,None,:].contiguous(); cosine=phase.cos().T.float()[None,:,None,:].contiguous()
        self.relative=nn.ModuleList([Relative(t,capacity,output,sine,cosine) for t in table.split(64,-1)])
    def forward(self,x,valid):
        n=self.norm(x); q,k,v=self.q(n),self.k(n),self.v(n)
        mask=(1-valid.transpose(1,3))*(-40000)
        outputs=[]
        for i in range(8):
            s=slice(i*64,(i+1)*64)
            score=torch.matmul(k[:,s].permute(0,2,3,1),(q[:,s]+self.u[:,s]).transpose(1,2)).transpose(1,2)
            relative=self.relative[i](q[:,s]+self.v_bias[:,s])
            probability=((score+relative)*(64**-.5)+mask).softmax(1)
            outputs.append(torch.matmul(v[:,s].transpose(1,2),probability.transpose(1,2)).transpose(1,2))
        return self.out(torch.cat(outputs,1))


class Block(nn.Module):
    def __init__(self,source,capacity,relative_attention='full-fourier'):
        super().__init__()
        self.ff1=FeedForward(source.feed_forward1,source.norm_feed_forward1)
        self.attention=Attention(source.self_attn,source.norm_self_att,capacity,relative_attention)
        self.conv=Convolution(source.conv,source.norm_conv)
        self.ff2=FeedForward(source.feed_forward2,source.norm_feed_forward2)
        self.norm=Norm(source.norm_out)
    def forward(self,x,valid):
        x=x+.5*self.ff1(x); x=x+self.attention(x,valid); x=x+self.conv(x,valid)
        return self.norm(x+.5*self.ff2(x))


class Encoder(nn.Module):
    def __init__(self,model,capacity,relative_attention='full-fourier'):
        super().__init__()
        self.blocks=nn.ModuleList([Block(x,capacity,relative_attention) for x in model.encoder.layers])
        self.project=linear(model.encoder_projector); self.ctc=linear(model.ctc_head)
        self.register_buffer('indices',torch.arange(1025).float()[None,:,None,None])
    def forward(self,hidden,valid):
        for block in self.blocks: hidden=block(hidden,valid)
        logits=self.ctc(hidden)
        tokens=torch.where(logits==logits.amax(1,keepdim=True),self.indices,1025.).amin(1,keepdim=True)
        return self.project(hidden),tokens


class Subsampling(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.layers=copy.deepcopy(model.encoder.subsampling.layers)
        self.project=linear(model.encoder.subsampling.linear)
    def forward(self,mel,mask1,mask2,mask3):
        x=mel.transpose(2,3); masks=[mask1,mask2,mask3]; index=-1
        for layer in self.layers:
            x=layer(x)
            if isinstance(layer,nn.Conv2d):
                if layer.stride[0]==2: index+=1
                x=x*masks[index]
        return self.project(x.permute(0,1,3,2).reshape(1,2560,1,-1))


class Decoder(nn.Module):
    def __init__(self,model):
        super().__init__()
        recurrent=nn.Linear(640,2560,bias=False); recurrent.weight=model.decoder.lstm.weight_hh_l0
        self.hh=linear(recurrent); self.project=linear(model.decoder.decoder_projector); self.head=linear(model.joint.head)
        self.register_buffer('indices',torch.arange(1025).float()[None,:,None,None])
        self.register_buffer('durations',torch.arange(5).float()[None,:,None,None])
    def forward(self,gates,hidden,cell,prediction,encoder,update):
        i,f,g,o=(self.hh(hidden)+gates).chunk(4,1)
        c=f.sigmoid()*cell+i.sigmoid()*g.tanh(); h=o.sigmoid()*c.tanh()
        prediction=self.project(h)*update+prediction*(1-update)
        hidden=h*update+hidden*(1-update); cell=c*update+cell*(1-update)
        logits=self.head(F.relu(prediction+encoder)); tokens=logits[:,:1025]; duration=logits[:,1025:]
        tokens=torch.where(tokens==tokens.amax(1,keepdim=True),self.indices,1025.).amin(1,keepdim=True)
        duration=torch.where(duration==duration.amax(1,keepdim=True),self.durations,5.).amin(1,keepdim=True)
        return hidden,cell,prediction,tokens,duration
