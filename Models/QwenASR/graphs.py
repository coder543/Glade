"""Qwen3-ASR-specific prefill and batched, cache-preserving generation graphs."""
import importlib.util
import sys
from pathlib import Path
import torch
from torch import nn

_spec = importlib.util.spec_from_file_location('qwen_forced_aligner_ane',
    Path(__file__).resolve().parents[1]/'QwenForcedAligner'/'ane.py')
_shared = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _shared
_spec.loader.exec_module(_shared)
Subsampling,AudioEncoder,TextBlock,Norm,linear,attention,compress = (
    getattr(_shared,name) for name in ['Subsampling','AudioEncoder','TextBlock','Norm','linear','attention','compress'])


class Prefill(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.layers = nn.ModuleList([TextBlock(layer) for layer in sources])

    def forward(self, hidden, cos, sin, mask):
        keys, values = [], []
        for layer in self.layers:
            n = layer.norm1(hidden)
            qs = layer.normalize_heads(layer.q(n), layer.qnorm, cos, sin)
            ks = layer.normalize_heads(layer.k(n), layer.knorm, cos, sin)
            v = layer.v(n)
            vs = v.split(layer.dim, 1)
            keys.append(torch.cat(ks, 1)); values.append(v)
            hidden = hidden + layer.out(torch.cat([attention(q, ks[i//layer.groups],
                vs[i//layer.groups], layer.scale, mask) for i, q in enumerate(qs)], 1))
            n = layer.norm2(hidden)
            gate = layer.gate(n)
            hidden = hidden + layer.down((gate/(1+torch.exp(-gate))) * (layer.up(n)*layer.mlp_scale))
        return hidden, torch.cat(keys, 1), torch.cat(values, 1)


class Decode(nn.Module):
    """Each spatial-height lane has independent, untruncated KV history.

    Return only the newly computed KV position. The host appends it in place;
    returning every cache slot at every generated token wastes memory traffic.
    """
    def __init__(self, layers, split_cache_attention=False):
        super().__init__()
        self.layers = layers
        self.split_cache_attention = split_cache_attention

    def forward(self, hidden, cos, sin, mask, keys, values):
        # Token/lane contiguous for projections, independent H lanes for attention.
        next_keys, next_values = [], []
        for i, layer in enumerate(self.layers):
            n = layer.norm1(hidden)
            qs = layer.normalize_heads(layer.q(n), layer.qnorm, cos, sin)
            current_k = torch.cat(layer.normalize_heads(layer.k(n), layer.knorm, cos, sin), 1)
            current_v = layer.v(n)
            past_k = keys[:,i*1024:(i+1)*1024]
            past_v = values[:,i*1024:(i+1)*1024]
            if self.split_cache_attention:
                ks,vs = past_k.split(layer.dim,1),past_v.split(layer.dim,1)
                current_ks = current_k.transpose(2,3).split(layer.dim,1)
                current_vs = current_v.transpose(2,3).split(layer.dim,1)
                attended = torch.cat([cache_attention(q.transpose(2,3),ks[j//layer.groups],vs[j//layer.groups],
                    current_ks[j//layer.groups],current_vs[j//layer.groups],layer.scale,mask).transpose(2,3)
                    for j,q in enumerate(qs)],1)
            else:
                ks = torch.cat([past_k,current_k.transpose(2,3)],-1).split(layer.dim,1)
                vs = torch.cat([past_v,current_v.transpose(2,3)],-1).split(layer.dim,1)
                attended = torch.cat([attention(q.transpose(2,3),ks[j//layer.groups],vs[j//layer.groups],
                    layer.scale,mask).transpose(2,3) for j,q in enumerate(qs)],1)
            hidden = hidden + layer.out(attended)
            n = layer.norm2(hidden); gate = layer.gate(n)
            hidden = hidden + layer.down((gate/(1+torch.exp(-gate))) * (layer.up(n)*layer.mlp_scale))
            next_keys.append(current_k); next_values.append(current_v)
        return hidden, torch.cat(next_keys, 1), torch.cat(next_values, 1)


class ChunkedPrefill(nn.Module):
    """Experimental causal prompt blocks with complete readonly past KV.

    This changes the evaluation schedule, not the sequence or its attention
    context. Only the new block's KV is returned for the host to append.
    """
    def __init__(self, layers, query_positions):
        super().__init__()
        self.layers = layers
        self.query_positions = query_positions

    def forward(self, hidden, cos, sin, mask, keys, values):
        next_keys, next_values = [], []
        for i, layer in enumerate(self.layers):
            n = layer.norm1(hidden)
            qs = layer.normalize_heads(layer.q(n), layer.qnorm, cos, sin)
            current_ks = layer.normalize_heads(layer.k(n), layer.knorm, cos, sin)
            current_v = layer.v(n)
            current_vs = current_v.split(layer.dim, 1)
            past_ks = keys[:, i*1024:(i+1)*1024].split(layer.dim, 1)
            past_vs = values[:, i*1024:(i+1)*1024].split(layer.dim, 1)
            attended = []
            for j, q in enumerate(qs):
                head = j // layer.groups
                scaled = (q * layer.scale).transpose(1, 2)
                past_scores = torch.matmul(past_ks[head].permute(0, 2, 3, 1), scaled).transpose(1, 2)
                current_scores = torch.matmul(current_ks[head].permute(0, 2, 3, 1), scaled).transpose(1, 2)
                probabilities = (torch.cat([past_scores, current_scores], 1) + mask).softmax(1)
                past = torch.matmul(past_vs[head].transpose(1, 2),
                    probabilities[:, :-self.query_positions].transpose(1, 2)).transpose(1, 2)
                current = torch.matmul(current_vs[head].transpose(1, 2),
                    probabilities[:, -self.query_positions:].transpose(1, 2)).transpose(1, 2)
                attended.append(past + current)
            hidden = hidden + layer.out(torch.cat(attended, 1))
            n = layer.norm2(hidden); gate = layer.gate(n)
            hidden = hidden + layer.down((gate / (1 + torch.exp(-gate))) * (layer.up(n) * layer.mlp_scale))
            next_keys.append(torch.cat(current_ks, 1)); next_values.append(current_v)
        return hidden, torch.cat(next_keys, 1), torch.cat(next_values, 1)


class PaddedBatchDecode(nn.Module):
    """Independent decode lanes with the same projection width as prefill.

    Keep the full hidden output so unused projection positions are explicit.
    This experiment tests whether the compiler can share the prefill weight
    bank. Only the first `lanes` positions represent generated tokens.
    """
    def __init__(self, layers, lanes, projection_positions):
        super().__init__()
        self.layers, self.lanes, self.projection_positions = layers, lanes, projection_positions

    def forward(self, hidden, cos, sin, mask, keys, values):
        next_keys, next_values = [], []
        for i, layer in enumerate(self.layers):
            n = layer.norm1(hidden)
            qs = layer.normalize_heads(layer.q(n), layer.qnorm, cos, sin)
            current_k = torch.cat(layer.normalize_heads(layer.k(n), layer.knorm, cos, sin), 1)[...,:self.lanes]
            current_v = layer.v(n)[...,:self.lanes]
            ks = keys[:,i*1024:(i+1)*1024].split(layer.dim,1)
            vs = values[:,i*1024:(i+1)*1024].split(layer.dim,1)
            current_ks = current_k.transpose(2,3).split(layer.dim,1)
            current_vs = current_v.transpose(2,3).split(layer.dim,1)
            attended = torch.cat([cache_attention(q[...,:self.lanes].transpose(2,3),ks[j//layer.groups],vs[j//layer.groups],
                current_ks[j//layer.groups],current_vs[j//layer.groups],layer.scale,mask).transpose(2,3)
                for j,q in enumerate(qs)],1)
            attended = torch.nn.functional.pad(attended,(0,self.projection_positions-self.lanes))
            hidden = hidden + layer.out(attended)
            n = layer.norm2(hidden); gate = layer.gate(n)
            hidden = hidden + layer.down((gate/(1+torch.exp(-gate))) * (layer.up(n)*layer.mlp_scale))
            next_keys.append(current_k); next_values.append(current_v)
        return hidden, torch.cat(next_keys,1), torch.cat(next_values,1)


def compress_shared_text(module, inputs, precision):
    """Preserve module identity for several entrypoints with one layer bank."""
    if precision == 'fp16': return module.half()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode
    for layer in module.layers:
        layer.mlp_scale=1/256;layer.down.weight.data*=256
    config=QuantizerConfig(global_config=None,execution_mode=ExecutionMode.EAGER)
    config.set_module_type(nn.Conv2d,ModuleQuantizerConfig.presets.w8(axis=0))
    quantizer=Quantizer(module.eval().float(),config)
    quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()


def cache_attention(q,k,v,current_k,current_v,scale,mask):
    """Exact softmax over history + current token, without copying full KV tensors."""
    scaled = q*scale
    scores = torch.matmul(k.permute(0,2,3,1),scaled.transpose(1,2)).transpose(1,2)
    current_score = (current_k*scaled).sum(1,keepdim=True)
    probability = (torch.cat([scores,current_score],1)+mask).softmax(1)
    # Keep this slice shape-independent: graph-mode quantization records Python
    # shape integers from its calibration input before other contexts export.
    past = torch.matmul(v.transpose(1,2),probability[:,:-1].transpose(1,2)).transpose(1,2)
    return past+current_v*probability[:,-1:]


class VocabularyHead(nn.Module):
    """Select exact argmax partition/offset, without transferring 152K logits."""
    def __init__(self, norm, source):
        super().__init__()
        self.norm = Norm(norm, True)
        self.parts = nn.ModuleList()
        self.partition_size = 2048
        for weight in source.weight.detach().split(self.partition_size, 0):
            projection = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device='meta')
            projection.weight = nn.Parameter(weight)
            self.parts.append(linear(projection))
        self.register_buffer('indices', torch.arange(self.partition_size).float()[None, :, None, None])

    def forward(self, hidden):
        x = self.norm(hidden)
        scores, indices = [], []
        for head in self.parts:
            logits = head(x)
            score = logits.amax(1, keepdim=True)
            index = torch.where(logits == score, self.indices[:, :logits.shape[1]], 2048.).amin(1, keepdim=True)
            scores.append(score); indices.append(index)
        return torch.cat(scores + indices, 1)
