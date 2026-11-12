"""Bounded six-layer streaming encoder step, with no full-audio recomputation."""
import math
import torch
from torch import nn

HISTORY = [18, 18, 15, 15, 18, 18]
QUERIES = [10, 13, 13, 13, 16, 19]
KEYS = [15 + q for q in QUERIES]
AHEAD = [3, 3, 0, 0, 3, 3]


class Dense(nn.Conv2d):
    def __init__(self, state, name):
        w = state[name + '.weight']; b = state.get(name + '.bias')
        super().__init__(w.shape[1], w.shape[0], 1, bias=b is not None)
        self.weight = nn.Parameter(w[:, :, None, None].clone())
        if b is not None:
            self.bias = nn.Parameter(b.clone())


class Norm(nn.Module):
    def __init__(self, gamma):
        super().__init__(); self.weight = nn.Parameter((1 + gamma)[None, :, None, None].clone())
    def forward(self, x):
        centered = (x - x.mean(1, keepdim=True)) * 2
        return centered * torch.rsqrt(centered.square().mean(1, keepdim=True) + 4e-5) * self.weight


class Layer(nn.Module):
    def __init__(self, state, index):
        super().__init__(); p = f'model.encoder.layers.{index}.'
        self.n1 = Norm(state[p + 'input_layernorm.gamma']); self.n2 = Norm(state[p + 'post_attention_layernorm.gamma'])
        for name in ['q', 'k', 'v', 'o']:
            setattr(self, name, Dense(state, p + f'self_attn.{name}_proj'))
        self.up = Dense(state, p + 'mlp.fc1'); self.down = Dense(state, p + 'mlp.fc2')
    def forward(self, x, mask):
        h = self.n1(x)
        q = self.q(h[:, :, :, 15:]).reshape(8, 40, 1, -1)
        k = self.k(h).reshape(8, 40, 1, -1); v = self.v(h).reshape(8, 40, 1, -1)
        scores = torch.matmul(k.permute(0, 2, 3, 1), (q / math.sqrt(40)).transpose(1, 2)).transpose(1, 2)
        probs = (scores + mask).softmax(1)
        attended = torch.matmul(v.transpose(1, 2), probs.transpose(1, 2)).transpose(1, 2).reshape(1, 320, 1, -1)
        y = x[:, :, :, 15:] + self.o(attended)
        return y + self.down(torch.nn.functional.gelu(self.up(self.n2(y)), approximate='none'))


class EncoderStep(nn.Module):
    def __init__(self, state):
        super().__init__(); self.layers = nn.ModuleList([Layer(state, i) for i in range(6)])
    def forward(self, new, history, masks):
        hidden = new; outputs = []; h = 0; m = 0
        for layer, past, keys, queries in zip(self.layers, HISTORY, KEYS, QUERIES):
            x = torch.cat([history[:, :, :, h:h + past], hidden], -1)
            mask = masks[:, m:m + keys * queries].reshape(1, keys, 1, queries)
            hidden = layer(x, mask); outputs.append(hidden)
            h += past; m += keys * queries
        return torch.cat(outputs, -1)


def masks(end):
    parts = []
    for k, q, ahead in zip(KEYS, QUERIES, AHEAD):
        qp = torch.arange(end - q, end)[:, None]; kp = torch.arange(end - k, end)[None]
        delta = qp - kp
        valid = (kp >= 0) & (((delta >= 0) & (delta < 16)) | ((delta < 0) & (-delta <= ahead)))
        # Discarded negative startup queries get a diagonal dummy entry, so
        # softmax stays finite without exposing invalid keys to valid queries.
        valid |= (qp < 0) & (qp == kp)
        parts.append(torch.where(valid.T, 0., -40000.).reshape(-1))
    return torch.cat(parts).reshape(1, -1, 1, 1)
