"""GPU-specific cached generation: fused QKV, Linear projections and SDPA.

The public cache I/O remains compatible with the ANE prefill. Transposes here
are layout adapters, not copies to the CPU or changes to attention history.
"""
import torch
from torch import nn
from torch.nn import functional as F


def linear(source):
    result=nn.Linear(source.in_features,source.out_features,bias=False,device='meta')
    result.weight=nn.Parameter(source.weight.detach())
    return result


class RMSNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach())
        self.epsilon = source.variance_epsilon

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.epsilon)).to(x.dtype) * self.weight


class DecoderLayer(nn.Module):
    def __init__(self, source):
        super().__init__()
        attention, mlp = source.self_attn, source.mlp
        self.norm1 = RMSNorm(source.input_layernorm)
        self.norm2 = RMSNorm(source.post_attention_layernorm)
        self.qkv = nn.Linear(2048,4096,bias=False,device='meta')
        self.qkv.weight = nn.Parameter(torch.cat([attention.q_proj.weight,attention.k_proj.weight,attention.v_proj.weight],0))
        self.out = linear(attention.o_proj)
        self.up,self.gate,self.down = [linear(x) for x in [mlp.up_proj,mlp.gate_proj,mlp.down_proj]]
        self.register_buffer('qk_weight',torch.cat([attention.q_norm.weight[None].repeat(16,1),attention.k_norm.weight[None].repeat(8,1)]).detach())
        self.epsilon = attention.q_norm.variance_epsilon
        self.mlp_scale = 1.

    def forward(self, hidden, cos, sin, mask, keys, values):
        batch = hidden.shape[0]
        qkv = self.qkv(self.norm1(hidden)).reshape(batch,1,32,128).transpose(1,2)
        qk = qkv[:,:24].float()
        qk = (qk * torch.rsqrt(qk.square().mean(-1,keepdim=True)+self.epsilon)).to(hidden.dtype)
        qk = qk * self.qk_weight[None,:,None,:]
        first,second = qk.chunk(2,-1)
        qk = qk*cos + torch.cat([-second,first],-1)*sin
        query,current_k,current_v = qk[:,:16],qk[:,16:],qkv[:,24:]
        attended = F.scaled_dot_product_attention(query,torch.cat([keys,current_k],2),
            torch.cat([values,current_v],2),attn_mask=mask,enable_gqa=True)
        hidden = hidden + self.out(attended.transpose(1,2).reshape(batch,1,2048))
        normalized = self.norm2(hidden)
        up = self.up(normalized)*self.mlp_scale
        hidden = hidden + self.down(up*F.silu(self.gate(normalized)))
        return hidden,current_k,current_v


class Decode(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(x) for x in sources])

    def forward(self, hidden, cos, sin, mask, keys, values):
        batch,context = keys.shape[2:]
        hidden = hidden[0,:,0].T[:,None,:]
        cos,sin = [x[0,:,0].T[:,None,None,:] for x in [cos,sin]]
        mask = mask[0,:,:,0].T[:,None,None,:]
        keys,values = [x.reshape(len(self.layers),8,128,batch,context).permute(0,3,1,4,2) for x in [keys,values]]
        new_keys,new_values = [],[]
        for index,layer in enumerate(self.layers):
            hidden,k,v = layer(hidden,cos,sin,mask,keys[index],values[index])
            new_keys.append(k[:,:,0].flatten(1).T[None,:,None,:])
            new_values.append(v[:,:,0].flatten(1).T[None,:,None,:])
        return hidden[:,0].T[None,:,None,:],torch.cat(new_keys,1),torch.cat(new_values,1)


class VocabularyHead(nn.Module):
    def __init__(self, norm, head):
        super().__init__()
        self.norm,self.head = RMSNorm(norm),linear(head)
        self.register_buffer('indices',torch.arange(2048).float()[None,None,:])

    def forward(self, hidden):
        logits = self.head(self.norm(hidden[0,:,0].T))
        logits = F.pad(logits,(0,75*2048-logits.shape[-1]),value=-float('inf')).reshape(-1,75,2048)
        scores = logits.amax(-1,keepdim=True)
        offsets = torch.where(logits==scores,self.indices,2048.).amin(-1)
        return torch.cat([scores[:,:,0],offsets],1).T[None,:,None,:]


def compress(module, inputs, precision):
    # Preserve gated-MLP range in FP16 without changing its mathematical product.
    for layer in module.modules():
        if isinstance(layer,DecoderLayer):
            layer.mlp_scale = 1/256
            layer.down.weight.data *= 256
    if precision == 'fp16': return module.half()
    from coreai_opt.quantization import Quantizer,QuantizerConfig,ModuleQuantizerConfig,ExecutionMode
    # Keep authored FP32 normalization casts until the final FP16 export.
    # Graph-mode preparation with FP32 examples folds those casts into dtype
    # assertions; converting that captured graph to FP16 makes them invalid.
    config = QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    config.set_module_type(nn.Linear,ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer = Quantizer(module.eval().float(),config)
    quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()
