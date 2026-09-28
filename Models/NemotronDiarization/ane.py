"""Specialized full-context diarization encoder through public Core AI operations."""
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
        centered = x - x.mean(1, keepdim=True)
        return (centered * torch.rsqrt(centered.square().mean(1, keepdim=True) + self.epsilon)
                * self.weight + self.bias)


class Attention(nn.Module):
    def __init__(self, source, capacity, rotary, query_tile=0, fused_qkv=False):
        super().__init__()
        self.q, self.k, self.v, self.out = [linear(p) for p in
            (source.q_proj, source.k_proj, source.v_proj, source.o_proj)]
        self.heads = source.config.num_attention_heads
        self.width = source.head_dim
        self.query_tile = query_tile or capacity
        self.fused_qkv = fused_qkv
        if fused_qkv:
            self.qkv = nn.Conv2d(self.q.in_channels, 3*self.q.out_channels, 1,
                                bias=self.q.bias is not None, device='meta')
            self.qkv.weight = nn.Parameter(torch.cat([self.q.weight, self.k.weight, self.v.weight], 0))
            if self.q.bias is not None:
                self.qkv.bias = nn.Parameter(torch.cat([self.q.bias, self.k.bias, self.v.bias], 0))
            del self.q, self.k, self.v
        assert source.num_key_value_groups == 1
        cos, sin = rotary(torch.zeros(1, capacity, self.heads*self.width),
                          torch.arange(capacity)[None, :])
        self.register_buffer('cos', cos.transpose(1, 2).unsqueeze(2))
        self.register_buffer('sin', sin.transpose(1, 2).unsqueeze(2))

    def rotate(self, x):
        a, b = x.chunk(2, 1)
        return x*self.cos + torch.cat([-b, a], 1)*self.sin

    def forward(self, x, valid):
        q, k, v = self.qkv(x).chunk(3, 1) if self.fused_qkv else (self.q(x), self.k(x), self.v(x))
        mask = (1-valid.transpose(1, 3)) * -40000
        outputs = []
        for i in range(self.heads):
            part = slice(i*self.width, (i+1)*self.width)
            qi, ki = self.rotate(q[:, part]), self.rotate(k[:, part])
            tiles = []
            for start in range(0, x.shape[-1], self.query_tile):
                query = qi[..., start:start+self.query_tile]
                scores = torch.matmul(ki.permute(0, 2, 3, 1), query.transpose(1, 2)).transpose(1, 2)
                probability = (scores*(self.width**-0.5)+mask).softmax(1)
                tiles.append(torch.matmul(v[:, part].transpose(1, 2),
                                          probability.transpose(1, 2)).transpose(1, 2))
            outputs.append(torch.cat(tiles, -1))
        return self.out(torch.cat(outputs, 1))


class Block(nn.Module):
    def __init__(self, source, capacity, rotary, query_tile=0, fused_qkv=False):
        super().__init__()
        self.norm1, self.norm2 = Norm(source.layer_norm1), Norm(source.layer_norm2)
        self.attention = Attention(source.self_attn, capacity, rotary, query_tile, fused_qkv)
        self.up, self.down = linear(source.mlp.fc1), linear(source.mlp.fc2)
        assert source.mlp.config.hidden_act == 'gelu'

    def forward(self, x, valid):
        x = x + self.attention(self.norm1(x), valid)
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate='none'))


class Encoder(nn.Module):
    """Input: pre-normalization stacked-feature embeddings and valid-prefix mask.

    Output retains BC1S-compatible axes: [1, speakers, subframes, positions].
    The 8 subframes at each encoder position form consecutive 10 ms outputs.
    All cached and new positions are recomputed, as in the source model.
    """
    def __init__(self, source, capacity, query_tile=0, fused_qkv=False):
        super().__init__()
        tower = source.model.audio_tower
        self.norm_in, self.norm_out = Norm(tower.input_layer_norm), Norm(tower.layer_norm)
        self.blocks = nn.ModuleList([Block(layer, capacity, tower.rotary_emb, query_tile, fused_qkv) for layer in tower.layers])
        self.project = linear(source.model.proj)
        original = source.model.upsampler.conv
        self.upsample = nn.Conv2d(original.in_channels, original.out_channels,
            (1, 3), padding=(0, 1), bias=True, device='meta')
        self.upsample.weight = nn.Parameter(original.weight.detach().unsqueeze(2))
        self.upsample.bias = nn.Parameter(original.bias.detach())
        self.head, self.classifier = linear(source.classifier.dense), linear(source.classifier.out_proj)
        self.factor = source.config.head_config.subsampling_factor
        self.head_width = source.config.head_config.hidden_size

    def forward(self, hidden, valid):
        x = self.norm_in(hidden)
        for block in self.blocks:
            x = block(x, valid)
        # The source conv sees zero beyond the actual unpadded sequence extent.
        x = self.upsample(self.project(self.norm_out(x))*valid)
        x = x.reshape(1, self.factor, self.head_width, x.shape[-1]).transpose(1, 2)
        return self.classifier(F.relu(self.head(F.relu(x))))


def compress(module, inputs, precision):
    if precision == 'fp16':
        return module.half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    # Keep the small, task-sensitive output path in FP16 initially.
    for name in ['project', 'upsample', 'head', 'classifier']:
        config.set_module_name(name, None)
    quantizer = Quantizer(module.eval().float(), config)
    quantizer.prepare(inputs).half()
    return quantizer.finalize().half()
