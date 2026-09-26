"""Granite NAR math in channels-first, static shapes for Core AI.

Architecture follows IBM's Apache-2.0 checkpoint implementation. Layout follows
Apple's Core AI model-authoring guidance. No causal mask or persistent KV cache:
every editor layer attends to the entire valid audio and edit sequence.
"""
import torch
from torch import nn
from torch.nn import functional as F


def bc1s(x):
    return x.transpose(1, 2).unsqueeze(2)


def bsc(x):
    return x.squeeze(2).transpose(1, 2)


def linear(source):
    result = nn.Conv2d(source.in_features, source.out_features, 1, bias=source.bias is not None,
                       device="meta", dtype=source.weight.dtype)
    result.weight = nn.Parameter(source.weight.detach().reshape(source.out_features, source.in_features, 1, 1))
    if source.bias is not None:
        result.bias = nn.Parameter(source.bias.detach())
    return result


class Norm(nn.Module):
    def __init__(self, source, rms=False):
        super().__init__()
        self.rms = rms
        self.eps = source.variance_epsilon if rms else source.eps
        self.weight = nn.Parameter(source.weight.detach().reshape(1, -1, 1, 1))
        self.bias = None if rms else nn.Parameter(source.bias.detach().reshape(1, -1, 1, 1))

    def forward(self, x):
        if self.rms:
            # Granite has sparse activations above 8,000. Squaring those in
            # FP16 overflows. Divide before squaring and scale epsilon by the
            # same factor: mathematically identical RMS normalization.
            scale = x.abs().amax(1, keepdim=True).clamp_min(1)
            y = x / scale
            epsilon = (self.eps / scale) / scale
        else:
            y = x - x.mean(1, keepdim=True)
            epsilon = self.eps
        y = y * torch.rsqrt((y * y).mean(1, keepdim=True) + epsilon)
        y = y * self.weight
        return y if self.bias is None else y + self.bias


def attention(q, k, v, scale, mask=None, relative=None, prescale=False):
    # Softmax over channels (keys), with query positions in the contiguous axis.
    if prescale:
        q = q * scale
    score = torch.matmul(k.permute(0, 2, 3, 1), q.transpose(1, 2)).transpose(1, 2)
    if not prescale:
        score = score * scale
    if relative is not None:
        score = score + relative
    if mask is not None:
        score = score + mask
    probability = score.softmax(dim=1)
    return torch.matmul(v.transpose(1, 2), probability.transpose(1, 2)).transpose(1, 2)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=1)
    return x * cos + torch.cat([-b, a], dim=1) * sin


class EditorLayer(nn.Module):
    def __init__(self, source):
        super().__init__()
        a, m = source.self_attn, source.mlp
        self.norm1, self.norm2 = Norm(source.input_layernorm, True), Norm(source.post_attention_layernorm, True)
        self.q, self.k, self.v, self.o = (linear(p) for p in (a.q_proj, a.k_proj, a.v_proj, a.o_proj))
        self.gate, self.up, self.down = (linear(p) for p in (m.gate_proj, m.up_proj, m.down_proj))
        self.dim = a.head_dim
        self.groups = a.num_key_value_groups
        self.scale = a.scaling
        self.residual = source.residual_multiplier
        # The last layer has exceptionally large MLP activations. Folding its
        # residual multiplier into the down projection avoids an overflowing
        # unscaled convolution result on ANE. Also shift three exponent bits
        # from the gated activation into the weights, without clipping values.
        self.mlp_input_scale = 0.125 if a.layer_idx == 39 else 1.0
        self.mlp_output_scale = self.residual
        if a.layer_idx == 39:
            self.down.weight = nn.Parameter(self.down.weight.detach() * (8 * self.residual))
            if self.down.bias is not None:
                self.down.bias = nn.Parameter(self.down.bias.detach() * self.residual)
            self.mlp_output_scale = 1.0

    def forward(self, x, cos, sin, mask):
        n = self.norm1(x)
        qs = [rotate(q, cos, sin) for q in self.q(n).split(self.dim, dim=1)]
        ks = [rotate(k, cos, sin) for k in self.k(n).split(self.dim, dim=1)]
        vs = self.v(n).split(self.dim, dim=1)
        attended = torch.cat([
            attention(q, ks[i // self.groups], vs[i // self.groups], self.scale, mask, prescale=True)
            for i, q in enumerate(qs)
        ], dim=1)
        x = x + self.o(attended) * self.residual
        n = self.norm2(x)
        return x + self.down(F.silu(self.gate(n)) * (self.up(n) * self.mlp_input_scale)) * self.mlp_output_scale


class Editor(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList([EditorLayer(layer) for layer in layers])

    def forward(self, hidden, cos, sin, mask):
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, mask)
        return hidden


class FeedForward(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm = Norm(source.pre_norm)
        self.up, self.down = linear(source.up_proj), linear(source.down_proj)

    def forward(self, x):
        return self.down(F.silu(self.up(self.norm(x))))


class ConformerAttention(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm = Norm(source.pre_norm)
        self.q, self.kv, self.out = linear(source.to_q), linear(source.to_kv), linear(source.to_out)
        self.context, self.dim, self.scale = source.context_size, source.dim_head, source.scale
        c = self.context
        # Compute Q·relative once for all relative distances, then select each
        # query/key distance. Avoid a C x C x D embedding activation per head.
        rel = source.rel_pos_emb.weight[source.max_pos_emb - c + 1:source.max_pos_emb + c]
        self.relative = nn.Conv2d(self.dim, 2 * c - 1, 1, bias=False, device="meta")
        self.relative.weight = nn.Parameter(rel[:, :, None, None].contiguous())
        indices = torch.arange(c).reshape(1, -1) - torch.arange(c).reshape(-1, 1) + c - 1
        self.register_buffer("relative_indices", indices[None, :, None, :])

    def forward(self, x, mask):
        b, d, _, s = x.shape
        c = self.context
        n = self.norm(x)
        if s % c:
            n = F.pad(n, (0, c - s % c))
        windows = n.shape[-1] // c
        n = n.reshape(b, d, windows, c).permute(0, 2, 1, 3).reshape(b * windows, d, 1, c)
        qs = self.q(n).split(self.dim, dim=1)
        k, v = self.kv(n).chunk(2, dim=1)
        ks, vs = k.split(self.dim, dim=1), v.split(self.dim, dim=1)
        ys = []
        for q, k, v in zip(qs, ks, vs):
            relative = self.relative(q)
            relative = torch.gather(relative, 1, self.relative_indices.expand(b * windows, -1, -1, -1))
            ys.append(attention(q, k, v, self.scale, mask, relative * self.scale))
        y = torch.cat(ys, dim=1)
        y = y.reshape(b, windows, d, c).permute(0, 2, 1, 3).reshape(b, d, 1, windows * c)
        return self.out(y[..., :s])


class ConformerConv(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm = Norm(source.norm)
        self.up = self.convert(source.up_conv)
        self.depth = self.convert(source.depth_conv.conv, padding=source.depth_conv.padding[0])
        self.down = self.convert(source.down_conv)
        bn = source.batch_norm
        scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        self.register_buffer("bn_scale", scale.reshape(1, -1, 1, 1))
        self.register_buffer("bn_bias", (bn.bias.detach() - bn.running_mean * scale).reshape(1, -1, 1, 1))

    def fold_batchnorm(self):
        """Fold inference BatchNorm into the preceding depthwise convolution."""
        scale = self.bn_scale.flatten()
        bias = self.depth.bias.detach() if self.depth.bias is not None else torch.zeros_like(scale)
        self.depth.weight = nn.Parameter(self.depth.weight.detach() * scale[:, None, None, None])
        self.depth.bias = nn.Parameter(bias * scale + self.bn_bias.flatten())
        self.bn_scale = torch.ones_like(self.bn_scale)
        self.bn_bias = torch.zeros_like(self.bn_bias)

    @staticmethod
    def convert(source, padding=0):
        layer = nn.Conv2d(source.in_channels, source.out_channels, (1, source.kernel_size[0]),
                          padding=(0, padding), groups=source.groups, bias=source.bias is not None,
                          device="meta", dtype=source.weight.dtype)
        layer.weight = nn.Parameter(source.weight.detach().unsqueeze(2))
        if source.bias is not None:
            layer.bias = nn.Parameter(source.bias.detach())
        return layer

    def forward(self, x, valid):
        a, b = self.up(self.norm(x)).chunk(2, dim=1)
        # Padding must be zero before the temporal convolution, including its
        # bias/normalization inputs. It must never leak from the padded suffix.
        y = self.depth(a * b.sigmoid() * valid)
        return self.down(F.silu(y * self.bn_scale + self.bn_bias))


class ConformerBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(source.ff1), FeedForward(source.ff2)
        self.attn, self.conv, self.norm = ConformerAttention(source.attn), ConformerConv(source.conv), Norm(source.post_norm)

    def forward(self, x, mask, valid):
        x = x + self.ff1(x) * 0.5
        x = x + self.attn(x, mask)
        x = x + self.conv(x, valid)
        x = x + self.ff2(x) * 0.5
        return self.norm(x) * valid


class Encoder(nn.Module):
    def __init__(self, source, indices=(4, 8, 12, -1)):
        super().__init__()
        self.input = linear(source.input_linear)
        self.layers = nn.ModuleList([ConformerBlock(layer) for layer in source.layers])
        self.out, self.out_mid = linear(source.out), linear(source.out_mid)
        self.mid_layer = source.config.self_conditioning_layer
        self.indices = [len(self.layers) if i == -1 else i for i in indices]
        self.pool = source.config.bpe_pooling_window

    def forward(self, features, attention_mask, valid):
        x = self.input(features)
        outputs = []
        importance = valid
        for i, layer in enumerate(self.layers, start=1):
            x = layer(x, attention_mask, valid)
            if i == self.mid_layer:
                probs = self.out(x).softmax(dim=1)
                # Sum the nonblank posterior instead of subtracting a blank
                # probability rounded to 1 in FP16. The two are algebraically
                # equal; the sum avoids cancellation for quiet frames.
                importance = probs[:, 1:].sum(1, keepdim=True) * valid
                x = (x + self.out_mid(probs)) * valid
            if i in self.indices:
                outputs.append(x)
        return torch.cat(outputs, dim=1), posterior_pool(x, importance, self.pool)


def posterior_pool(hidden, importance, window):
    if hidden.shape[-1] % window:
        pad = window - hidden.shape[-1] % window
        hidden, importance = F.pad(hidden, (0, pad)), F.pad(importance, (0, pad))
    # IBM uses w / (sum(w) + 1e-8). Scaling numerator and denominator
    # equally keeps that epsilon representable in FP16, including silence.
    weights = importance.reshape(1, 1, -1, window) * 1024
    weights = weights / (weights.sum(-1, keepdim=True) + 1.024e-5)
    return (hidden.reshape(1, hidden.shape[1], -1, window) * weights).sum(-1).unsqueeze(2)


class CrossAttention(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.q, self.k, self.v, self.out = (linear(p) for p in
                                           (source.q_proj, source.k_proj, source.v_proj, source.o_proj))
        self.dim = source.head_dim

    def forward(self, query, encoded):
        qs = self.q(query).split(self.dim, dim=1)
        ks, vs = self.k(encoded).split(self.dim, dim=1), self.v(encoded).split(self.dim, dim=1)
        return self.out(torch.cat([attention(q, k, v, self.dim ** -0.5)
                                   for q, k, v in zip(qs, ks, vs)], dim=1))


class ProjectorLayer(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm1, self.norm2 = Norm(source.attn_norm), Norm(source.mlp_norm)
        self.attn = CrossAttention(source.cross_attention)
        self.up, self.down = linear(source.mlp.fc1), linear(source.mlp.fc2)

    def forward(self, query, encoded):
        query = query + self.attn(self.norm1(query), encoded)
        return query + self.down(F.silu(self.up(self.norm2(query))))


class Projector(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.config = source.config
        self.norms = nn.ModuleList([Norm(n) for n in source.layer_norms])
        self.project = linear(source.layer_projector)
        self.layers = nn.ModuleList([ProjectorLayer(layer) for layer in source.qformer.layers])
        self.query = nn.Parameter(bc1s(source.query.detach()))
        self.positions = nn.Parameter(bc1s(source.window_positions.detach()))
        self.norm, self.out = Norm(source.out_norm), linear(source.out_linear)

    def forward(self, multi, valid):
        c = self.config
        inputs = multi.split(c.encoder_dim, dim=1)
        hidden = F.gelu(self.project(torch.cat([n(x) for n, x in zip(self.norms, inputs)], dim=1))) * valid
        s, d, block = hidden.shape[-1], hidden.shape[1], c.block_size
        if s % block:
            hidden = F.pad(hidden, (0, block - s % block))
        n = hidden.shape[-1] // block
        hidden = hidden.reshape(1, d, n, block).permute(0, 2, 1, 3).reshape(n, d, 1, block)
        count = block // c.downsample_rate
        query = hidden.reshape(n, d, count, c.downsample_rate).mean(-1).unsqueeze(2) + self.query
        encoded = hidden + self.positions
        for layer in self.layers:
            query = layer(query, encoded)
        query = query.reshape(1, n, d, count).permute(0, 2, 1, 3).reshape(1, d, 1, n * count)
        return self.out(self.norm(query))


class GreedyHead(nn.Module):
    """Bound vocabulary scratch space; only winning IDs leave the graph.

    Splitting the vocabulary also keeps convolution channel counts bounded.
    Ties retain the earliest vocabulary index, matching torch.argmax.
    """
    def __init__(self, source, chunk=2048, norm=None):
        super().__init__()
        self.norm = Norm(norm, True) if norm is not None else nn.Identity()
        self.heads = nn.ModuleList()
        self.chunk = chunk
        self.register_buffer("local_indices", torch.arange(chunk, dtype=torch.float16).reshape(1, -1, 1, 1))
        for start in range(0, source.out_features, chunk):
            stop = min(start + chunk, source.out_features)
            layer = nn.Conv2d(source.in_features, stop - start, 1, bias=source.bias is not None,
                              device="meta", dtype=source.weight.dtype)
            layer.weight = nn.Parameter(source.weight[start:stop].detach()[:, :, None, None])
            if source.bias is not None:
                layer.bias = nn.Parameter(source.bias[start:stop].detach())
            self.heads.append(layer)

    def forward(self, hidden):
        hidden = self.norm(hidden)
        scores, ids = [], []
        for head in self.heads:
            logits = head(hidden)
            values = logits.amax(dim=1, keepdim=True)
            candidates = self.local_indices[:, :head.out_channels]
            indices = torch.where(logits == values, candidates, self.chunk).amin(dim=1, keepdim=True)
            scores.append(values)
            # Every local index is in 0...2047, exactly representable in FP16.
            # Avoid the current Core AI ANE delegate's integer I/O assertion.
            # The host combines the tiny per-partition maxima in vocabulary order.
            ids.append(indices)
        return torch.cat(scores, dim=1), torch.cat(ids, dim=1)
