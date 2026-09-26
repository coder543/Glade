"""Granite Speech 5 TurboCTC, authored for public Core AI export.

The two subsampling blocks and self-conditioning are checkpoint semantics.
Attention windows keep their global phase; convolution spans window boundaries.
Padding masks are applied before the temporal convolution, after GLU/bias.
"""
import torch
from torch import nn
from torch.nn import functional as F


def linear(source):
    layer = nn.Conv2d(source.in_features, source.out_features, 1,
                      bias=source.bias is not None, device="meta")
    layer.weight = nn.Parameter(source.weight.detach()[:, :, None, None])
    if source.bias is not None:
        layer.bias = nn.Parameter(source.bias.detach())
    return layer


class Norm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach()[None, :, None, None])
        self.bias = nn.Parameter(source.bias.detach()[None, :, None, None])
        self.epsilon = source.eps

    def forward(self, x):
        y = x - x.mean(1, keepdim=True)
        return y * torch.rsqrt((y * y).mean(1, keepdim=True) + self.epsilon) * self.weight + self.bias


class FeedForward(nn.Module):
    def __init__(self, source, norm):
        super().__init__()
        self.norm = Norm(norm)
        self.up, self.down = linear(source.linear1), linear(source.linear2)

    def forward(self, x):
        return self.down(F.silu(self.up(self.norm(x))))


class Attention(nn.Module):
    def __init__(self, source, norm, window_batch=4, batched_heads=False, relative_attention='gather'):
        super().__init__()
        self.norm = Norm(norm)
        self.batched_heads = batched_heads
        assert relative_attention in ('gather', 'fourier')
        self.relative_attention = relative_attention
        self.heads = source.config.num_attention_heads
        self.out = linear(source.o_proj)
        if batched_heads:
            self.qkv = nn.Conv2d(source.q_proj.in_features, 3*source.q_proj.out_features, 1, bias=False, device='meta')
            self.qkv.weight = nn.Parameter(torch.cat([p.weight.detach() for p in
                (source.q_proj, source.k_proj, source.v_proj)], 0)[:, :, None, None])
        else:
            self.q, self.k, self.v = [linear(v) for v in (source.q_proj, source.k_proj, source.v_proj)]
        self.context, self.dim, self.scale = source.context_size, source.head_dim, source.scaling
        self.window_batch = window_batch
        c, center = self.context, source.config.max_position_embeddings
        self.relative = nn.Conv2d(self.dim, 2*c-1, 1, bias=False, device="meta")
        self.relative.weight = nn.Parameter(source.rel_pos_emb.weight.detach()[center-c+1:center+c, :, None, None].contiguous())
        indices = torch.arange(c)[None, :] - torch.arange(c)[:, None] + c - 1
        self.register_buffer("relative_indices", indices[None, :, None, :])
        if relative_attention == 'fourier':
            from fourier_attention import FourierRelative
            self.relative = FourierRelative(self.relative)

    def forward(self, x, valid):
        c, s = self.context, x.shape[-1]
        windows = s // c
        n = self.norm(x)
        def windowed(y):
            if self.batched_heads:
                return y.reshape(1, self.heads, self.dim, windows, c).permute(0, 3, 1, 2, 4).reshape(windows*self.heads, self.dim, 1, c)
            return y.reshape(1, y.shape[1], windows, c).permute(0, 2, 1, 3).reshape(windows, -1, 1, c)
        q, k, v = [windowed(y) for y in self.qkv(n).chunk(3, 1)] if self.batched_heads else [windowed(p(n)) for p in (self.q, self.k, self.v)]
        mask = (1-valid.reshape(windows, c, 1, 1)) * -40000
        batch = self.window_batch
        if self.batched_heads:
            mask = mask.repeat_interleave(self.heads, dim=0)
            windows *= self.heads
            batch *= self.heads
        outputs = []
        for left in range(0, windows, batch):
            right = min(windows, left+batch)
            heads = []
            for qi, ki, vi in zip(q[left:right].split(self.dim, 1), k[left:right].split(self.dim, 1), v[left:right].split(self.dim, 1)):
                relative = self.relative(qi)
                if self.relative_attention == 'gather':
                    relative = torch.gather(relative, 1, self.relative_indices.expand(right-left, -1, -1, -1))
                score = torch.matmul(ki.permute(0, 2, 3, 1), qi.transpose(1, 2)).transpose(1, 2)
                probability = ((score + relative) * self.scale + mask[left:right]).softmax(1)
                heads.append(torch.matmul(vi.transpose(1, 2), probability.transpose(1, 2)).transpose(1, 2))
            outputs.append(torch.cat(heads, 1))
        if self.batched_heads:
            y = torch.cat(outputs, 0).reshape(1, s//c, self.heads, self.dim, c).permute(0, 2, 3, 1, 4).reshape_as(x)
        else:
            y = torch.cat(outputs, 0).reshape(1, windows, x.shape[1], c).permute(0, 2, 1, 3).reshape_as(x)
        return self.out(y)


class Convolution(nn.Module):
    def __init__(self, source, norm, split_glu=False):
        super().__init__()
        self.norm, self.up, self.down = Norm(norm), linear(source.pointwise_lin1), linear(source.pointwise_lin2)
        self.split_glu = split_glu
        if split_glu:
            width = self.up.out_channels // 2
            projections = []
            for first in (0, width):
                projection = nn.Conv2d(self.up.in_channels, width, 1,
                    bias=self.up.bias is not None, device='meta')
                projection.weight = nn.Parameter(self.up.weight.detach()[first:first+width])
                if self.up.bias is not None:
                    projection.bias = nn.Parameter(self.up.bias.detach()[first:first+width])
                projections.append(projection)
            self.value, self.gate = projections
            del self.up
        d = source.depthwise_conv
        self.depth = nn.Conv2d(d.in_channels, d.out_channels, (1, d.kernel_size[0]),
            stride=(1, d.stride[0]), padding=(0, d.padding[0]), groups=d.groups, bias=False, device="meta")
        self.depth.weight = nn.Parameter(d.weight.detach().unsqueeze(2))
        bn = source.norm
        scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        self.register_buffer("bn_scale", scale[None, :, None, None])
        self.register_buffer("bn_bias", (bn.bias.detach() - bn.running_mean * scale)[None, :, None, None])

    def forward(self, x, valid):
        normalized = self.norm(x)
        if self.split_glu:
            a, b = self.value(normalized), self.gate(normalized)
        else:
            a, b = self.up(normalized).chunk(2, 1)
        y = self.depth(a * b.sigmoid() * valid)
        return self.down(F.silu(y * self.bn_scale + self.bn_bias))


class Block(nn.Module):
    def __init__(self, source, subsample, window_batch, batched_heads=False, relative_attention='gather', split_glu=False):
        super().__init__()
        self.ff1 = FeedForward(source.feed_forward1, source.norm_feed_forward1)
        self.ff2 = FeedForward(source.feed_forward2, source.norm_feed_forward2)
        self.attention = Attention(source.self_attn, source.norm_self_att, window_batch, batched_heads, relative_attention)
        self.conv = Convolution(source.conv, source.norm_conv, split_glu)
        self.norm, self.subsample = Norm(source.norm_out), subsample

    def forward(self, x, valid):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attention(x, valid)
        y = self.conv(x, valid)
        if self.subsample:
            x = x.reshape(1, x.shape[1], -1, 2).mean(-1).unsqueeze(2)
            valid = valid.reshape(1, 1, -1, 2).amin(-1).unsqueeze(2)
        x = x + y
        return self.norm(x + 0.5 * self.ff2(x)) * valid, valid


class Stage(nn.Module):
    def __init__(self, model, start, stop, window_batch=4, batched_heads=False, relative_attention='gather', split_glu=False, partition_head=False):
        super().__init__()
        self.start, self.stop = start, stop
        enc = model.encoder
        self.input = linear(enc.input_linear) if start == 0 else nn.Identity()
        self.layers = nn.ModuleList([Block(enc.layers[i], i in enc.config.subsample_layers, window_batch, batched_heads, relative_attention, split_glu) for i in range(start, stop)])
        if start <= 7 < stop:
            self.mid_out, self.mid_in = linear(enc.out), linear(enc.out_mid)
        if stop == 16:
            self.partition_head = partition_head
            if partition_head:
                self.heads = nn.ModuleList()
                source = model.ctc_head
                for first in range(0, source.out_features, 2048):
                    projection = nn.Conv2d(source.in_features, 2048, 1,
                        bias=source.bias is not None, device='meta')
                    projection.weight = nn.Parameter(source.weight.detach()[first:first+2048, :, None, None])
                    if source.bias is not None:
                        projection.bias = nn.Parameter(source.bias.detach()[first:first+2048])
                    self.heads.append(projection)
            else:
                self.head = linear(model.ctc_head)
            self.register_buffer("local_indices", torch.arange(2048, dtype=torch.float32)[None, :, None, None])

    def forward(self, hidden, valid):
        x = self.input(hidden) * valid
        for i, layer in enumerate(self.layers, self.start):
            x, valid = layer(x, valid)
            if i == 7:
                x = (x + self.mid_in(self.mid_out(x).softmax(1))) * valid
        if self.stop == 16:
            # Float16 cannot exactly represent all 16K token IDs. Local indices
            # in 2048-token partitions are exact; resolve eight winners on CPU.
            parts = [head(x) for head in self.heads] if self.partition_head else self.head(x).split(2048, 1)
            scores, indices = [], []
            for part in parts:
                score = part.amax(1, keepdim=True)
                index = torch.where(part == score, self.local_indices, 2048).amin(1, keepdim=True)
                scores.append(score)
                indices.append(index)
            return torch.cat(scores, 1), torch.cat(indices, 1)
        return x


def compress(module, inputs, precision, preserve_down=False, preserve_ctc=False, preserve_relative=False):
    if precision == "fp16":
        return module.eval().half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    if preserve_relative:
        for name, child in module.named_modules():
            if isinstance(child, nn.Conv2d) and '.relative' in name:
                config.set_module_name(name, None)
    if preserve_down:
        for name, child in module.named_modules():
            if isinstance(child, nn.Conv2d) and name.endswith(".conv.down"):
                config.set_module_name(name, None)
    if preserve_ctc:
        for name, child in module.named_modules():
            if isinstance(child, nn.Conv2d) and (name in ['mid_out', 'mid_in', 'head'] or name.startswith('heads.')):
                config.set_module_name(name, None)
    quantizer = Quantizer(module.eval().float(), config)
    quantizer.prepare(tuple(v.float() for v in inputs.values())).half()
    return quantizer.finalize().half()
