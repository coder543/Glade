"""V2 FastConformer expressed as channels-first public Core AI graphs."""
import copy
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


class Norm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach()[None, :, None, None])
        self.bias = nn.Parameter(source.bias.detach()[None, :, None, None])
        self.epsilon = source.eps

    def forward(self, x):
        y = x-x.mean(1, keepdim=True)
        return y*torch.rsqrt(y.square().mean(1, keepdim=True)+self.epsilon)*self.weight+self.bias


class FeedForward(nn.Module):
    def __init__(self, source, norm):
        super().__init__()
        self.norm, self.up, self.down = Norm(norm), linear(source.linear1), linear(source.linear2)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.down(self.activation(self.up(self.norm(x))))


class Attention(nn.Module):
    def __init__(self, source, norm, capacity, query_tile=0, vectorized=False):
        super().__init__()
        self.norm = Norm(norm)
        self.query_tile = query_tile or capacity
        self.vectorized = vectorized
        self.q, self.k, self.v, self.out = [linear(x) for x in
            (source.q_proj, source.k_proj, source.v_proj, source.o_proj)]
        self.register_buffer('u', source.bias_u.detach().reshape(1, 1024, 1, 1))
        self.register_buffer('v_bias', source.bias_v.detach().reshape(1, 1024, 1, 1))
        position = torch.arange(capacity-1, -capacity, -1).float()[:, None]
        angle = position / (10000**(torch.arange(0, 1024, 2).float()/1024))[None, :]
        positional = torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
        projected = F.linear(positional, source.relative_k_proj.weight.detach())
        self.relative = nn.ModuleList()
        for weight in projected.split(128, -1):
            layer = nn.Conv2d(128, 2*capacity-1, 1, bias=False, device='meta')
            layer.weight = nn.Parameter(weight[:, :, None, None].contiguous())
            self.relative.append(layer)
        if vectorized:
            self.relative_group = nn.Conv2d(1024, 8*(2*capacity-1), 1, groups=8, bias=False, device='meta')
            self.relative_group.weight = nn.Parameter(torch.cat([r.weight for r in self.relative], 0))
            self.relative = nn.ModuleList()
        indices = torch.arange(capacity)[:, None]-torch.arange(capacity)[None, :]+capacity-1
        self.register_buffer('indices', indices[None, :, None, :])

    def forward(self, x, valid):
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        if self.vectorized:
            assert x.shape[2] == 1
            batch, width = x.shape[0], x.shape[-1]
            scores = torch.matmul(k.reshape(batch,8,128,width).transpose(2,3),
                                 (q+self.u).reshape(batch,8,128,width))
            relative = self.relative_group(q+self.v_bias).reshape(batch,8,2*width-1,width)
            indices = self.indices.squeeze(2).unsqueeze(1).expand(batch,8,-1,-1)
            relative = torch.gather(relative, 2, indices)
            scores = (scores+relative)*(128**-0.5)+(1-valid.reshape(batch,1,width,1))*(-40000)
            prob = scores.reshape(batch*8,width,1,width).softmax(1).reshape(batch,8,width,width)
            output = torch.matmul(v.reshape(batch,8,128,width),prob).reshape(batch,1024,1,width)
            return self.out(output)
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for i in range(8):
            part = slice(i*128, (i+1)*128)
            ki, vi = k[:, part], v[:, part]
            tiles = []
            for first in range(0, x.shape[-1], self.query_tile):
                last = min(x.shape[-1], first+self.query_tile)
                qi = q[:, part, :, first:last]
                score = torch.matmul(ki.permute(0, 2, 3, 1), (qi+self.u[:, part]).transpose(1, 2)).transpose(1, 2)
                indices = self.indices[..., first:last].expand(x.shape[0], -1, x.shape[2], -1)
                relative = torch.gather(self.relative[i](qi+self.v_bias[:, part]), 1, indices)
                prob = ((score+relative)*(128**-0.5)+mask).softmax(1)
                tiles.append(torch.matmul(vi.transpose(1, 2), prob.transpose(1, 2)).transpose(1, 2))
            outputs.append(torch.cat(tiles, -1))
        return self.out(torch.cat(outputs, 1))


class Convolution(nn.Module):
    def __init__(self, source, norm):
        super().__init__()
        self.norm = Norm(norm)
        def conv(c):
            d = nn.Conv2d(c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                padding=(0, c.padding[0]), groups=c.groups, bias=c.bias is not None, device='meta')
            d.weight = nn.Parameter(c.weight.detach().unsqueeze(2))
            if c.bias is not None:
                d.bias = nn.Parameter(c.bias.detach())
            return d
        self.up, self.depth, self.down = [conv(c) for c in
            (source.pointwise_conv1, source.depthwise_conv, source.pointwise_conv2)]
        bn = source.norm
        scale = bn.weight.detach()/torch.sqrt(bn.running_var+bn.eps)
        self.register_buffer('scale', scale[None, :, None, None])
        self.register_buffer('bias', (bn.bias.detach()-bn.running_mean*scale)[None, :, None, None])
        self.activation = nn.SiLU()

    def forward(self, x, valid):
        a, b = self.up(self.norm(x)).chunk(2, 1)
        y = self.depth(a*b.sigmoid()*valid)
        return self.down(self.activation(y*self.scale+self.bias))


class Block(nn.Module):
    def __init__(self, source, capacity, query_tile=0, vectorized=False):
        super().__init__()
        self.ff1 = FeedForward(source.feed_forward1, source.norm_feed_forward1)
        self.attention = Attention(source.self_attn, source.norm_self_att, capacity, query_tile, vectorized)
        self.conv = Convolution(source.conv, source.norm_conv)
        self.ff2 = FeedForward(source.feed_forward2, source.norm_feed_forward2)
        self.norm = Norm(source.norm_out)

    def forward(self, x, valid):
        x = x+0.5*self.ff1(x)
        x = x+self.attention(x, valid)
        x = x+self.conv(x, valid)
        return self.norm(x+0.5*self.ff2(x))


class WideRelativeProjection(nn.Module):
    """Flatten independent lanes around either exact relative basis's1x1 ops."""
    def __init__(self, source):
        super().__init__()
        self.project, self.output = source.project, source.output
        self.register_buffer('sin', source.sin)
        self.register_buffer('cos', source.cos)

    def forward(self, q):
        b, channels, h, s = q.shape
        projected = self.project(q.reshape(b, channels, 1, h*s))
        a, v = projected.reshape(b, self.project.out_channels, h, s).chunk(2, 1)
        rotated = torch.cat([a*self.sin+v*self.cos, v*self.sin-a*self.cos], 1)
        return self.output(rotated.reshape(b, self.project.out_channels, 1, h*s)).reshape(b, s, h, s)


def fuse_attention_qkv(attention):
    """Combine rows without changing each output channel's W8 quantization axis."""
    projections = (attention.q, attention.k, attention.v)
    use_bias = any(projection.bias is not None for projection in projections)
    combined = nn.Conv2d(1024, 3072, 1, bias=use_bias, device='meta')
    combined.weight = nn.Parameter(torch.cat([projection.weight.detach() for projection in projections], 0))
    if use_bias:
        combined.bias = nn.Parameter(torch.cat([
            projection.bias.detach() if projection.bias is not None else
            torch.zeros(projection.out_channels, dtype=projection.weight.dtype,
                device=projection.weight.device) for projection in projections]))
    attention.qkv = combined
    attention.fused_qkv = True
    del attention.q, attention.k, attention.v


class Encoder(nn.Module):
    def __init__(self, model, capacity, start=0, stop=24, query_tile=0, factor_relative=False,
                 relative_attention=None, wide_spatial_projections=False, fused_qkv=False, split_glu=False):
        super().__init__()
        mode = relative_attention or ('sinusoidal' if factor_relative else 'gather')
        assert mode in ('gather', 'sinusoidal', 'fourier')
        assert not (query_tile and mode != 'gather')
        assert not (fused_qkv and (query_tile or wide_spatial_projections))
        self.wide_spatial_projections = wide_spatial_projections
        sources = model.encoder.layers[start:stop]
        if wide_spatial_projections:
            assert mode != 'gather' and query_tile == 0
            from wide_batch import WideBlock
            self.blocks = nn.ModuleList([WideBlock(source, capacity) for source in sources])
        else:
            # Replace each attention module before constructing the next block.
            # Long-context gather indices are quadratic and are unused by the
            # dense formulations; retaining 24 temporary copies wastes RAM.
            self.blocks = nn.ModuleList()
            for source in sources:
                block = Block(source, capacity, query_tile)
                if mode == 'sinusoidal' or (mode == 'gather' and fused_qkv):
                    assert query_tile == 0
                    from layout_attention import LayoutAttention
                    block.attention = LayoutAttention(source.self_attn, source.norm_self_att,
                        capacity, factor_relative=mode == 'sinusoidal')
                elif mode == 'fourier':
                    from fourier_attention import FourierAttention
                    block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
                self.blocks.append(block)
        if mode == 'fourier' and wide_spatial_projections:
            from fourier_attention import FourierAttention
            for block, source in zip(self.blocks, sources):
                attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
                # WideAttention preserves independent lanes for QK/V and
                # flattens pointwise projections. Replace only its basis.
                block.attention.relative = nn.ModuleList([
                    WideRelativeProjection(relative) for relative in attention.relative])
        if fused_qkv:
            for block in self.blocks:
                fuse_attention_qkv(block.attention)
        if split_glu:
            assert not wide_spatial_projections
            from conv_fusion import FusionConvolution
            for block, source in zip(self.blocks, sources):
                block.conv = FusionConvolution(source.conv, source.norm_conv, split_glu=True)
        self.project = linear(model.encoder_projector) if stop == 24 else nn.Identity()

    def forward(self, hidden, valid):
        for block in self.blocks:
            hidden = block(hidden, valid)
        if self.wide_spatial_projections:
            b, channels, h, s = hidden.shape
            projected = self.project(hidden.reshape(b, channels, 1, h*s))
            return projected.reshape(b, projected.shape[1], h, s)
        return self.project(hidden)


class Subsampling(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = copy.deepcopy(model.encoder.subsampling.layers)
        self.project = linear(model.encoder.subsampling.linear)
        self.strides_only = getattr(model, 'mask_subsampling_strides_only', False)
        self.cleaner = None
        if hasattr(model.encoder, 'frame_cleaner'):
            from FluidSpeech.encoder import FrameCleaner
            self.cleaner = FrameCleaner(model.encoder.frame_cleaner)

    def forward(self, mel, mask1, mask2, mask3, cleaner_mask=None):
        # mel [1,1,128,T], time is the contiguous spatial dimension.
        x = mel.transpose(2, 3)
        masks, index = [mask1, mask2, mask3], -1
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                if layer.stride[0] == 2:
                    index += 1
                if not self.strides_only or layer.stride[0] == 2:
                    x = x*masks[index]
        x = x.permute(0, 1, 3, 2).reshape(1, 4096, 1, -1)
        x = self.project(x)
        if self.cleaner is not None:
            if cleaner_mask is None:
                raise ValueError('FrameCleaner requires its finite physical frame mask')
            x = self.cleaner(x, cleaner_mask)
        return x


class SpeechEncoder(nn.Module):
    """Fuse the existing subsampling and encoder without a host handoff."""
    def __init__(self, model, capacity, query_tile=0, factor_relative=True,
                 relative_attention=None, wide_spatial_projections=False, fused_qkv=False, split_glu=False):
        super().__init__()
        self.subsampling = Subsampling(model)
        self.encoder = Encoder(model, capacity, query_tile=query_tile, factor_relative=factor_relative,
            relative_attention=relative_attention, wide_spatial_projections=wide_spatial_projections,
            fused_qkv=fused_qkv, split_glu=split_glu)

    def forward(self, mel, mask1, mask2, mask3, valid):
        return self.encoder(self.subsampling(mel, mask1, mask2, mask3), valid)


def compress(module, inputs, precision):
    if precision == 'fp16':
        return module.half().eval()
    if precision == 'lut4a16':
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from Phonon.compression import palettize
        return palettize(module, inputs)
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    # Relative position projections are constants, not learned weight matrices;
    # retain their precision for this first validated implementation.
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d) and ('.relative' in name or name.endswith('.conv.down')):
            config.set_module_name(name, None)
    quantizer = Quantizer(module, config)
    prepared = quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()
