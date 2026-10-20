"""Explicit-cache Pocket graphs. Preserve causal history and convolution tails."""
import torch
from torch import nn
from torch.nn import functional as F

class Activation:
    fp32_elu = True
    @classmethod
    def elu(cls,x):
        bounded=torch.minimum(x,torch.zeros_like(x))
        negative=torch.exp(bounded.float())-1 if cls.fp32_elu else torch.exp(bounded)-1
        return torch.where(x>=0,x,negative.to(x.dtype))

def projection(source):
    module = nn.Conv2d(source.weight.shape[1], source.weight.shape[0], 1,
                       bias=source.bias is not None, device='meta')
    module.weight = nn.Parameter(source.weight.detach()[:, :, None, None])
    if source.bias is not None: module.bias = nn.Parameter(source.bias.detach())
    return module

class Norm(nn.Module):
    fp32_statistics = True
    def __init__(self, source=None, width=None, eps=1e-6):
        super().__init__()
        self.eps = source.eps if source is not None else eps
        if source is not None:
            self.weight = nn.Parameter(source.weight.detach().reshape(1,-1,1,1))
            self.bias = nn.Parameter(source.bias.detach().reshape(1,-1,1,1))
    def forward(self, x):
        y=x.float() if self.fp32_statistics else x; y=y-y.mean(1,keepdim=True)
        y=y*torch.rsqrt(y.square().mean(1,keepdim=True)+self.eps)
        if hasattr(self,'weight'):
            y=y*(self.weight.float() if self.fp32_statistics else self.weight)+(self.bias.float() if self.fp32_statistics else self.bias)
        return y.to(x.dtype)

class TransformerBlock(nn.Module):
    headwise = False
    def __init__(self, source):
        super().__init__()
        self.qkv=projection(source.self_attn.in_proj); self.out=projection(source.self_attn.out_proj)
        self.up=projection(source.linear1);self.down=projection(source.linear2)
        self.norm1=Norm(source.norm1);self.norm2=Norm(source.norm2)
        self.width=source.self_attn.embed_dim;self.heads=source.self_attn.num_heads
        self.attention_width=source.self_attn.attn_dim
        self.kv_heads=source.self_attn.num_kv_heads
        self.dim=source.self_attn.dim_per_head
        for name,value in [('scale1',source.layer_scale_1),('scale2',source.layer_scale_2)]:
            self.register_buffer(name, value.scale.detach().reshape(1,-1,1,1) if hasattr(value,'scale') else torch.ones(1,1,1,1))
    def rotate(self, x, cos, sin):
        b,h,q,d=x.shape
        paired=x.reshape(b,h,q,d//2,2)
        real,imag=paired[...,0],paired[...,1]
        return torch.stack([real*cos-imag*sin,real*sin+imag*cos],-1).reshape(b,h,q,d)
    def forward(self, x, cos, sin, mask, keys, values):
        # Keep each grouped K/V head shared explicitly. Core AI can mis-fuse
        # repeated K/V tensors into an SDPA operation with inconsistent groups.
        if self.headwise or self.kv_heads != self.heads:
            qs,ks,vs=self.qkv(self.norm1(x)).split([self.attention_width,self.kv_heads*self.dim,self.kv_heads*self.dim],1)
            c,s=cos[0,0].T[None,:,None,:],sin[0,0].T[None,:,None,:]
            def rotate(y):
                paired=y.reshape(1,self.dim//2,2,y.shape[-1]);r,i=paired[:,:,0:1],paired[:,:,1:2]
                return torch.cat([r*c-i*s,r*s+i*c],2).reshape_as(y)
            next_k=[rotate(k) for k in ks.split(self.dim,1)]
            next_v=list(vs.split(self.dim,1));attended=[]
            for h,q in enumerate(qs.split(self.dim,1)):
                kh=h//(self.heads//self.kv_heads)
                q=rotate(q);k=next_k[kh];v=next_v[kh]
                past_k=keys[:,kh].transpose(1,2).unsqueeze(2)
                past_v=values[:,kh].transpose(1,2).unsqueeze(2)
                all_k=torch.cat([past_k,k],-1);all_v=torch.cat([past_v,v],-1)
                score=torch.matmul(all_k.permute(0,2,3,1),(q*(self.dim**-.5)).transpose(1,2)).transpose(1,2)
                probability=(score+mask.permute(0,3,1,2)).softmax(1)
                attended.append(torch.matmul(all_v.transpose(1,2),probability.transpose(1,2)).transpose(1,2))
            x=x+self.out(torch.cat(attended,1))*self.scale1
            return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))*self.scale2,\
                torch.cat(next_k,1).reshape(1,self.kv_heads,self.dim,x.shape[-1]).transpose(2,3),\
                torch.cat(next_v,1).reshape(1,self.kv_heads,self.dim,x.shape[-1]).transpose(2,3)
        q,k,v=self.qkv(self.norm1(x)).split([self.attention_width,self.kv_heads*self.dim,self.kv_heads*self.dim],1)
        q=q.reshape(1,self.heads,self.dim,x.shape[-1]).transpose(2,3)
        k=k.reshape(1,self.kv_heads,self.dim,x.shape[-1]).transpose(2,3)
        v=v.reshape(1,self.kv_heads,self.dim,x.shape[-1]).transpose(2,3)
        q,k=self.rotate(q,cos,sin),self.rotate(k,cos,sin)
        k_all=torch.cat([keys,k],2);v_all=torch.cat([values,v],2)
        scores=torch.matmul(q*(self.dim**-.5),k_all.transpose(-1,-2))+mask
        attended=torch.matmul(scores.softmax(-1),v_all)
        update=self.out(attended.transpose(2,3).reshape(1,self.attention_width,1,x.shape[-1]))
        x=x+update*self.scale1
        return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))*self.scale2,k,v

class FlowHead(nn.Module):
    def __init__(self, source, flow_type):
        super().__init__()
        if flow_type not in ("lsd", "drifting", "pointwise"):
            raise ValueError(f"Unsupported Pocket sampler: {flow_type}")
        self.flow_type=flow_type
        self.input=projection(source.input_proj);self.condition=projection(source.cond_embed)
        # Released one-step LSD has s=0 and t=1. Fold only this constant expression.
        if flow_type == 'lsd':
            t0=source.time_embed[0](torch.zeros(1,1));t1=source.time_embed[1](torch.ones(1,1))
            self.register_buffer('time',(t0+t1).detach().reshape(1,-1,1,1)/2)
        else:
            self.register_buffer('time',torch.zeros(1,source.model_channels,1,1))
        self.blocks=nn.ModuleList()
        for src in source.res_blocks:
            self.blocks.append(nn.ModuleDict(dict(norm=Norm(src.in_ln),mod=projection(src.adaLN_modulation[1]),
                up=projection(src.mlp[0]),down=projection(src.mlp[2]))))
        self.final_norm=Norm();self.final_mod=projection(source.final_layer.adaLN_modulation[1])
        self.final=projection(source.final_layer.linear)
    def forward(self, condition, noise):
        x=self.input(noise);y=self.condition(condition)+self.time
        y_silu=F.silu(y)
        for block in self.blocks:
            shift,scale,gate=block['mod'](y_silu).chunk(3,1)
            update=block['norm'](x)*(1+scale)+shift
            x=x+gate*block['down'](F.silu(block['up'](update)))
        shift,scale=self.final_mod(y_silu).chunk(2,1)
        sample=self.final(self.final_norm(x)*(1+scale)+shift)
        return sample if self.flow_type == "drifting" else noise+sample

class LanguageModel(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.layers=nn.ModuleList([TransformerBlock(x) for x in source.transformer.layers])
        self.norm=Norm(source.out_norm);self.input=projection(source.input_linear)
        self.flow=FlowHead(source.flow_net,source.flow_type);self.eos=projection(source.out_eos)
        self.z=projection(source.z_proj) if source.z_proj is not None else nn.Identity()
        self.prefill=True
    def forward(self, hidden, cos, sin, mask, keys, values, noise):
        next_k,next_v=[],[]
        for i,layer in enumerate(self.layers):
            hidden,k,v=layer(hidden,cos,sin,mask,keys[i:i+1],values[i:i+1])
            next_k.append(k);next_v.append(v)
        condition=self.z(self.norm(hidden))
        if self.prefill: result=condition
        else: result=self.flow(condition,noise)
        return result,self.eos(condition),torch.cat(next_k,0),torch.cat(next_v,0)

class StreamingConv(nn.Module):
    def __init__(self, source, layout, name, transpose=False):
        super().__init__(); self.transpose=transpose
        src=source.convtr if transpose else source.conv
        self.weight=nn.Parameter(src.weight.detach()[:,:,None,:])
        self.bias=nn.Parameter(src.bias.detach()) if src.bias is not None else None
        self.stride=src.stride[0];self.groups=src.groups;self.dilation=src.dilation[0]
        tail=src.kernel_size[0]-self.stride if transpose else (src.kernel_size[0]-1)*self.dilation+1-self.stride
        channels=src.out_channels if transpose else src.in_channels
        self.shape=(1,channels,1,tail)
        self.first=sum(r['count'] for r in layout);self.count=channels*tail
        layout.append(dict(name=name,shape=list(self.shape),first=self.first,count=self.count))
    def forward(self, x, state):
        if self.count: previous=state[:,self.first:self.first+self.count].reshape(self.shape)
        if self.transpose:
            if self.stride==16 and self.groups==self.shape[1] and self.weight.shape[1]==1:
                # Exact depthwise 32-tap / stride-16 overlap-add. Express the
                # learned phases as elementwise products, avoiding ANE's
                # unsupported input-interleave factor 16.
                assert self.bias is None and self.weight.shape[-1]==32
                current=self.weight[:,0,0,:16].reshape(1,self.groups,16,1)
                tail=self.weight[:,0,0,16:].reshape(1,self.groups,16,1)
                y=(x*current).transpose(2,3).reshape(1,self.groups,1,x.shape[-1]*16)
                if x.shape[-1]>1:
                    carry=(x[...,:-1]*tail).transpose(2,3).reshape(1,self.groups,1,(x.shape[-1]-1)*16)
                    y=y+torch.cat([previous,carry],-1)
                else:y=y+previous
                return y,(x[...,-1:]*tail).reshape(1,-1,1,1)
            if self.groups==1 and self.weight.shape[-1]==2*self.stride:
                # Each phase p receives W[p] from the current input and
                # W[stride+p] from the preceding input. Two pointwise banks
                # preserve the exact transposed-convolution overlap-add.
                s=self.stride;out=self.shape[1]
                first=self.weight[:,:,:,:s].permute(1,3,0,2).reshape(out*s,self.weight.shape[0],1,1)
                second=self.weight[:,:,:,s:].permute(1,3,0,2).reshape(out*s,self.weight.shape[0],1,1)
                def phases(z,w):
                    y=F.conv2d(z,w)
                    return y.reshape(1,out,s,z.shape[-1]).transpose(2,3).reshape(1,out,1,z.shape[-1]*s)
                y=phases(x,first)
                if x.shape[-1]>1:y=y+torch.cat([previous,phases(x[...,:-1],second)],-1)
                else:y=y+previous
                if self.bias is not None:y=y+self.bias[None,:,None,None]
                return y,phases(x[...,-1:],second).reshape(1,-1,1,1)
            y=F.conv_transpose2d(x,self.weight,None,stride=(1,self.stride),groups=self.groups)
            if self.bias is not None:y=y+self.bias[None,:,None,None]
            if not self.count:return y,state[:,:0]
            p=self.shape[-1]
            y=torch.cat([y[...,:p]+previous,y[...,p:]],-1)
            tail=y[...,-p:]
            if self.bias is not None:tail=tail-self.bias[None,:,None,None]
            return y[...,:-p],tail.reshape(1,-1,1,1)
        if self.count:x=torch.cat([previous,x],-1)
        y=F.conv2d(x,self.weight,self.bias,stride=(1,self.stride),dilation=(1,self.dilation),groups=self.groups)
        return y,x[...,-self.shape[-1]:].reshape(1,-1,1,1) if self.count else state[:,:0]

class Residual(nn.Module):
    def __init__(self, source, layout, name):
        super().__init__();self.layers=nn.ModuleList()
        for i,layer in enumerate(source.block):
            if hasattr(layer,'conv'):self.layers.append(StreamingConv(layer,layout,name+'.block.'+str(i)))
            else:self.layers.append(nn.ELU())
    def forward(self, x, state):
        original=x;tails=[]
        for layer in self.layers:
            if isinstance(layer,StreamingConv):x,tail=layer(x,state);tails.append(tail)
            else:x=Activation.elu(x)
        return original+x,tails

class Codec(nn.Module):
    def __init__(self, mimi, lm):
        super().__init__();self.layout=[]
        self.quantizer=nn.Conv2d(mimi.quantizer.output_proj.weight.shape[1],mimi.quantizer.output_proj.weight.shape[0],1,bias=False,device='meta')
        self.quantizer.weight=nn.Parameter(mimi.quantizer.output_proj.weight.detach()[:,:,:,None].transpose(2,3))
        self.register_buffer('std',lm.emb_std.detach().reshape(1,32,1,1))
        self.register_buffer('mean',lm.emb_mean.detach().reshape(1,32,1,1))
        self.upsample=StreamingConv(mimi.upsample.convtr,self.layout,'upsample.convtr',True)
        self.layers=nn.ModuleList([TransformerBlock(x) for x in mimi.decoder_transformer.transformer.layers])
        self.wave=nn.ModuleList()
        for i,layer in enumerate(mimi.decoder.model):
            name='decoder.model.'+str(i)
            if hasattr(layer,'convtr'):self.wave.append(StreamingConv(layer,self.layout,name,True))
            elif hasattr(layer,'conv'):self.wave.append(StreamingConv(layer,self.layout,name))
            elif hasattr(layer,'block'):self.wave.append(Residual(layer,self.layout,name))
            else:self.wave.append(nn.ELU())
    def forward(self, latent, cos, sin, mask, keys, values, state):
        x=self.quantizer(latent*self.std+self.mean)
        x,tail=self.upsample(x,state);tails=[tail];next_k,next_v=[],[]
        for i,layer in enumerate(self.layers):
            x,k,v=layer(x,cos,sin,mask,keys[i:i+1],values[i:i+1])
            next_k.append(k);next_v.append(v)
        for layer in self.wave:
            if isinstance(layer,StreamingConv):x,tail=layer(x,state);tails.append(tail)
            elif isinstance(layer,Residual):x,part=layer(x,state);tails.extend(part)
            else:x=Activation.elu(x)
        return x,torch.cat(next_k,0),torch.cat(next_v,0),torch.cat(tails,1)

class VoiceEncoder(nn.Module):
    """Causal Mimi prompt encoding with explicit state, then the speaker projection."""
    def __init__(self, mimi, lm):
        super().__init__();self.layout=[];self.wave=nn.ModuleList()
        for i,layer in enumerate(mimi.encoder.model):
            name='encoder.model.'+str(i)
            if hasattr(layer,'conv'):self.wave.append(StreamingConv(layer,self.layout,name))
            elif hasattr(layer,'block'):self.wave.append(Residual(layer,self.layout,name))
            else:self.wave.append(nn.ELU())
        projected=mimi.encoder_transformer
        assert projected.input_proj is None and isinstance(projected.output_projs[0],nn.Identity)
        self.layers=nn.ModuleList([TransformerBlock(x) for x in projected.transformer.layers])
        self.downsample=StreamingConv(mimi.downsample.conv,self.layout,'downsample.conv')
        self.speaker=nn.Conv2d(lm.speaker_proj_weight.shape[1],lm.speaker_proj_weight.shape[0],1,bias=False,device='meta')
        self.speaker.weight=nn.Parameter(lm.speaker_proj_weight.detach()[:,:,None,None])
    def forward(self, pcm, cos, sin, mask, keys, values, state, first):
        x=pcm;tails=[];next_k=[];next_v=[]
        for layer in self.wave:
            if isinstance(layer,StreamingConv):x,tail=layer(x,state);tails.append(tail)
            elif isinstance(layer,Residual):x,part=layer(x,state);tails.extend(part)
            else:x=Activation.elu(x)
        for i,layer in enumerate(self.layers):
            x,k,v=layer(x,cos,sin,mask,keys[i:i+1],values[i:i+1])
            next_k.append(k);next_v.append(v)
        layer=self.downsample
        previous=state[:,layer.first:layer.first+layer.count].reshape(layer.shape)
        previous=torch.where(first>0,x[...,:1].expand_as(previous),previous)
        x=torch.cat([previous,x],-1)
        tail=x[...,-layer.shape[-1]:].reshape(1,-1,1,1)
        x=F.conv2d(x,layer.weight,layer.bias,stride=(1,layer.stride),dilation=(1,layer.dilation),groups=layer.groups)
        tails.append(tail)
        return self.speaker(x),torch.cat(next_k,0),torch.cat(next_v,0),torch.cat(tails,1)
