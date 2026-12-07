"""Stateful 1.12-second Nemotron encoder using public Core AI operations.

Only new query frames traverse the blocks. Projected K/V and causal convolution
states persist between updates. No past audio is re-encoded, and every finite
relative-position-table sample is retained in its Fourier representation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def linear(source):
    target = nn.Conv2d(source.in_features, source.out_features, 1,
                       bias=source.bias is not None, device='meta')
    target.weight = nn.Parameter(source.weight.detach()[:, :, None, None])
    if source.bias is not None:
        target.bias = nn.Parameter(source.bias.detach())
    return target


def conv(source):
    target = nn.Conv2d(source.in_channels, source.out_channels, (1, source.kernel_size[0]),
                       groups=source.groups, bias=source.bias is not None, device='meta')
    target.weight = nn.Parameter(source.weight.detach().unsqueeze(2))
    if source.bias is not None:
        target.bias = nn.Parameter(source.bias.detach())
    return target


class Norm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach()[None, :, None, None])
        self.bias = nn.Parameter(source.bias.detach()[None, :, None, None])
        self.eps = source.eps

    def forward(self, x):
        y = x-x.mean(1, keepdim=True)
        return y*torch.rsqrt(y.square().mean(1, keepdim=True)+self.eps)*self.weight+self.bias


class FeedForward(nn.Module):
    def __init__(self, source, norm):
        super().__init__()
        self.norm, self.up, self.down = Norm(norm), linear(source.linear1), linear(source.linear2)

    def forward(self, x):
        x = self.up(self.norm(x))
        # The native fused SiLU discrepancy found in Parakeet warrants using
        # this equivalent expression first, then qualifying it independently.
        return self.down(x/(1+torch.exp(-x)))


class Relative(nn.Module):
    def __init__(self, table, query, history):
        super().__init__()
        keys = history+query
        period = keys+query-1
        assert table.shape == (period, 128) and period % 2 == 1
        offsets = torch.arange(period)
        offsets = torch.where(offsets < keys, offsets, offsets-period)
        spectrum = torch.fft.rfft(table.detach()[keys-1-offsets].double(), dim=0)/period
        cosine, sine = 2*spectrum.real, -2*spectrum.imag
        cosine[0] *= 0.5
        frequencies = spectrum.shape[0]
        self.project = nn.Conv2d(128, frequencies*2, 1, bias=False, device='meta')
        self.project.weight = nn.Parameter(torch.cat([sine, cosine], 0).float()[:, :, None, None].contiguous())
        qangle = (history+torch.arange(query).double())[:, None]*torch.arange(frequencies).double()[None, :]*(2*math.pi/period)
        kangle = torch.arange(keys).double()[:, None]*torch.arange(frequencies).double()[None, :]*(2*math.pi/period)
        self.register_buffer('sin', qangle.sin().T.float()[None, :, None, :].contiguous())
        self.register_buffer('cos', qangle.cos().T.float()[None, :, None, :].contiguous())
        self.output = nn.Conv2d(frequencies*2, keys, 1, bias=False, device='meta')
        self.output.weight = nn.Parameter(torch.cat([kangle.cos(), kangle.sin()], 1).float()[:, :, None, None].contiguous())

    def forward(self, q):
        a, b = self.project(q).chunk(2, 1)
        return self.output(torch.cat([a*self.sin+b*self.cos, b*self.sin-a*self.cos], 1))


class Attention(nn.Module):
    def __init__(self, source, norm, query=14, history=70, fused_qkv=False):
        super().__init__()
        self.history = history
        self.norm = Norm(norm)
        self.fused_qkv = fused_qkv
        self.out = linear(source.o_proj)
        if fused_qkv:
            self.qkv = nn.Conv2d(1024, 3072, 1, bias=source.q_proj.bias is not None, device='meta')
            self.qkv.weight = nn.Parameter(torch.cat([p.weight.detach() for p in
                (source.q_proj, source.k_proj, source.v_proj)], 0)[:, :, None, None])
            if source.q_proj.bias is not None:
                self.qkv.bias = nn.Parameter(torch.cat([p.bias.detach() for p in
                    (source.q_proj, source.k_proj, source.v_proj)], 0))
        else:
            self.q, self.k, self.v = [linear(x) for x in (source.q_proj, source.k_proj, source.v_proj)]
        self.register_buffer('u', source.bias_u.detach().reshape(1, 1024, 1, 1))
        self.register_buffer('v_bias', source.bias_v.detach().reshape(1, 1024, 1, 1))
        position = torch.arange(history+query-1, -query, -1).float()[:, None]
        inv = 1/(10000**(torch.arange(0, 1024, 2).float()/1024))
        angle = position*inv[None, :]
        positional = torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
        projected = F.linear(positional, source.relative_k_proj.weight.detach())
        self.relative = nn.ModuleList([Relative(t, query, history) for t in projected.split(128, -1)])

    def forward(self, x, key_cache, value_cache, mask, preview_gate=None):
        n = self.norm(x)
        if self.fused_qkv:
            q, new_k, new_v = self.qkv(n).chunk(3, 1)
        else:
            q, new_k, new_v = self.q(n), self.k(n), self.v(n)
        k = torch.cat([key_cache, new_k], -1)
        v = torch.cat([value_cache, new_v], -1)
        heads = []
        for i in range(8):
            part = slice(i*128, (i+1)*128)
            score = torch.matmul(k[:, part].permute(0, 2, 3, 1),
                (q[:, part]+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
            relative = self.relative[i](q[:, part]+self.v_bias[:, part])
            probability = ((score+relative)*(128**-0.5)+mask).softmax(1)
            heads.append(torch.matmul(v[:, part].transpose(1, 2), probability.transpose(1, 2)).transpose(1, 2))
        next_k, next_v = k[..., -self.history:], v[..., -self.history:]
        if preview_gate is not None:
            next_k = torch.where(preview_gate, k[..., 2:2+self.history], next_k)
            next_v = torch.where(preview_gate, v[..., 2:2+self.history], next_v)
        return self.out(torch.cat(heads, 1)), next_k, next_v


class Block(nn.Module):
    def __init__(self, source, fused_qkv=False, history=70, query=14):
        super().__init__()
        self.ff1 = FeedForward(source.feed_forward1, source.norm_feed_forward1)
        self.attention = Attention(source.self_attn, source.norm_self_att, query=query, history=history, fused_qkv=fused_qkv)
        self.norm_in, self.norm_conv = Norm(source.norm_conv), Norm(source.conv.norm)
        self.up, self.depth, self.down = [conv(c) for c in
            (source.conv.pointwise_conv1, source.conv.depthwise_conv, source.conv.pointwise_conv2)]
        self.ff2 = FeedForward(source.feed_forward2, source.norm_feed_forward2)
        self.norm_out = Norm(source.norm_out)

    def forward(self, x, key, value, convolution, mask, preview_gate=None):
        x = x+0.5*self.ff1(x)
        attended, key, value = self.attention(x, key, value, mask, preview_gate)
        x = x+attended
        a, b = self.up(self.norm_in(x)).chunk(2, 1)
        gates = torch.cat([convolution, a*b.sigmoid()], -1)
        y = self.norm_conv(self.depth(gates))
        x = x+self.down(y/(1+torch.exp(-y)))
        x = self.norm_out(x+0.5*self.ff2(x))
        next_convolution = gates[..., -8:]
        if preview_gate is not None:
            next_convolution = torch.where(preview_gate, gates[..., 2:10], next_convolution)
        return x, key, value, next_convolution


class Encoder(nn.Module):
    def __init__(self, model, fused_qkv=False, cache_history=None, query=14):
        super().__init__()
        history = cache_history or model.encoder.config.sliding_window-1
        self.blocks = nn.ModuleList([Block(layer, fused_qkv=fused_qkv, history=history, query=query) for layer in model.encoder.layers])
        self.project = linear(model.encoder_projector)
        self.has_prompt = hasattr(model, 'prompt_projector')
        if self.has_prompt:
            self.prompt_up = linear(model.prompt_projector.linear_1)
            self.prompt_down = linear(model.prompt_projector.linear_2)

    def forward(self, hidden, keys, values, convolutions, mask, prompt=None, preview_gate=None):
        next_keys, next_values, next_convolutions = [], [], []
        for i, block in enumerate(self.blocks):
            hidden, key, value, convolution = block(hidden, keys[i:i+1], values[i:i+1], convolutions[i:i+1], mask, preview_gate)
            next_keys.append(key); next_values.append(value); next_convolutions.append(convolution)
        if self.has_prompt:
            hidden = self.prompt_down(self.prompt_up(torch.cat([hidden, prompt], 1)).relu())
        return self.project(hidden), torch.cat(next_keys, 0), torch.cat(next_values, 0), torch.cat(next_convolutions, 0)


def compress(module, inputs, fp16_projector=False):
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d) and ('.relative.' in name or name.startswith('subsampling.')
                or (fp16_projector and (name == 'project' or name.startswith('prompt_')))):
            config.set_module_name(name, None)
    quantizer = Quantizer(module.eval().float(), config)
    quantizer.prepare(inputs).half()
    return quantizer.finalize().half()
