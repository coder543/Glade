"""Isolate real V2 block components for public-API, numerically checked timing."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from reference import load, features
from ane import Attention, Block, compress
from scratch_attention import HeadLocalAttention, estimate
from layout_attention import LayoutAttention, HeadBatchAttention, replace_norms
from attention_stages import AttentionStages, STAGES


class NativeSDPAAttention(Attention):
    """Preserve query-dependent relative scores as SDPA's additive mask."""
    def forward(self, x, valid):
        assert x.shape[2] == 1
        batch, width = x.shape[0], x.shape[-1]
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        relative = []
        for head in range(8):
            part = slice(head*128, (head+1)*128)
            index = self.indices.expand(batch,-1,-1,-1)
            relative.append(torch.gather(self.relative[head](q[:,part]+self.v_bias[:,part]),1,index))
        bias = torch.cat(relative,2).permute(0,2,3,1)*(128**-0.5)+(1-valid)*(-40000)
        def heads(y): return y.reshape(batch,8,128,width).transpose(2,3)
        output = torch.nn.functional.scaled_dot_product_attention(heads(q+self.u), heads(k), heads(v),
            attn_mask=bias, dropout_p=0., is_causal=False, scale=128**-0.5)
        return self.out(output.transpose(2,3).reshape(batch,1024,1,width))


class OnlineTiledAttention(Attention):
    """Exact dense attention via online softmax; SRAM placement remains compiler-owned."""
    def __init__(self, source, norm, capacity, query_tile, key_tile, slice_relative=False):
        super().__init__(source, norm, capacity, query_tile)
        self.key_tile = key_tile
        self.slice_relative = slice_relative

    def forward(self, x, valid):
        n = self.norm(x)
        q, k, v = self.q(n), self.k(n), self.v(n)
        width = x.shape[-1]
        heads = []
        for head in range(8):
            part = slice(head*128,(head+1)*128)
            queries = []
            for q0 in range(0,width,self.query_tile):
                q1 = min(width,q0+self.query_tile)
                qi = q[:,part,:,q0:q1]
                relative_all = None if self.slice_relative else self.relative[head](qi+self.v_bias[:,part])
                maximum = denominator = numerator = None
                for k0 in range(0,width,self.key_tile):
                    k1 = min(width,k0+self.key_tile)
                    ki, vi = k[:,part,:,k0:k1], v[:,part,:,k0:k1]
                    scores = torch.matmul(ki.permute(0,2,3,1),
                        (qi+self.u[:,part]).transpose(1,2)).transpose(1,2)
                    indices = self.indices[:,k0:k1,:,q0:q1].expand(x.shape[0],-1,x.shape[2],-1)
                    if self.slice_relative:
                        r0, r1 = k0-(q1-1)+width-1, (k1-1)-q0+width
                        rel = torch.nn.functional.conv2d(qi+self.v_bias[:,part], self.relative[head].weight[r0:r1])
                        rel = torch.gather(rel,1,indices-r0)
                    else:
                        rel = torch.gather(relative_all,1,indices)
                    scores = (scores+rel)*(128**-0.5)+(1-valid[...,k0:k1].transpose(1,3))*(-40000)
                    tile_max = scores.amax(1,keepdim=True)
                    updated = tile_max if maximum is None else torch.maximum(maximum,tile_max)
                    weights = torch.exp(scores-updated)
                    total = weights.sum(1,keepdim=True)
                    product = torch.matmul(vi.transpose(1,2),weights.transpose(1,2)).transpose(1,2)
                    if maximum is None:
                        denominator, numerator = total, product
                    else:
                        correction = torch.exp(maximum-updated)
                        denominator = denominator*correction+total
                        numerator = numerator*correction+product
                    maximum = updated
                queries.append(numerator/denominator)
            heads.append(torch.cat(queries,-1))
        return self.out(torch.cat(heads,1))


class Component(nn.Module):
    def __init__(self, model, capacity, part, tile, vectorized=False, native_sdpa=False, key_tile=0, slice_relative=False, head_group=0, out_chunk=0, separate_qkv=False, relative_shift=False, fused_qkv=False, native_norm=False, head_batch=0, factor_relative=False):
        super().__init__()
        self.block = Block(model.encoder.layers[0], capacity, tile, vectorized)
        if native_sdpa:
            source = model.encoder.layers[0]
            self.block.attention = NativeSDPAAttention(source.self_attn, source.norm_self_att, capacity)
        if key_tile:
            source = model.encoder.layers[0]
            self.block.attention = OnlineTiledAttention(source.self_attn, source.norm_self_att, capacity, tile, key_tile, slice_relative)
        if head_group:
            source = model.encoder.layers[0]
            self.block.attention = HeadLocalAttention(source.self_attn, source.norm_self_att, capacity, tile, head_group, out_chunk, separate_qkv)
        if relative_shift or fused_qkv or factor_relative:
            assert not (tile or vectorized or native_sdpa or key_tile or head_group)
            assert not (relative_shift and factor_relative)
            source = model.encoder.layers[0]
            self.block.attention = LayoutAttention(source.self_attn, source.norm_self_att, capacity, relative_shift, fused_qkv, factor_relative)
        if native_norm:
            replace_norms(self.block)
        if head_batch:
            assert not (tile or vectorized or native_sdpa or key_tile or head_group or relative_shift or fused_qkv or native_norm or factor_relative)
            source = model.encoder.layers[0]
            self.block.attention = HeadBatchAttention(source.self_attn, source.norm_self_att, capacity, head_batch)
        if part in STAGES:
            assert not (tile or vectorized or native_sdpa or key_tile or head_group or relative_shift or fused_qkv or native_norm or head_batch or factor_relative)
            source = model.encoder.layers[0]
            self.block.attention = AttentionStages(source.self_attn, source.norm_self_att, capacity, part)
        self.part = part

    def forward(self, hidden, valid):
        if self.part == 'ff1': return self.block.ff1(hidden)*valid
        if self.part == 'conv': return self.block.conv(hidden, valid)
        if self.part == 'attention' or self.part in STAGES: return self.block.attention(hidden, valid)
        return self.block(hidden, valid)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[192])
    p.add_argument('--parts', nargs='+', default=['ff1','conv','attention','block'])
    p.add_argument('--query-tile', type=int, default=0)
    p.add_argument('--query-tiles', type=int, nargs='+')
    p.add_argument('--batch', type=int, nargs='+', default=[1])
    p.add_argument('--spatial-batch', action='store_true')
    p.add_argument('--vectorized-attention', action='store_true')
    p.add_argument('--native-sdpa', action='store_true')
    p.add_argument('--key-tile', type=int, default=0)
    p.add_argument('--slice-relative', action='store_true')
    p.add_argument('--head-group', type=int, default=0)
    p.add_argument('--out-chunk', type=int, default=0)
    p.add_argument('--separate-qkv', action='store_true')
    p.add_argument('--relative-shift', action='store_true')
    p.add_argument('--fused-qkv', action='store_true')
    p.add_argument('--native-norm', action='store_true')
    p.add_argument('--head-batch', type=int, choices=[2,4,8], default=0)
    p.add_argument('--factor-relative', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    model, state = load(a.checkpoint)
    pcm, sr = sf.read(a.audio, dtype='float32')
    assert sr == 16000
    for capacity, batch, tile in [(s, b, t) for s in a.frames for b in a.batch for t in (a.query_tiles or [a.query_tile])]:
        mel, mask = features(pcm[:capacity*1280-160], state)
        active = (int(mask.sum())+7)//8
        x = mel.unsqueeze(1)
        for layer in model.encoder.subsampling.layers: x = layer(x)
        x = model.encoder.subsampling.linear(x.transpose(1,2).flatten(2))
        hidden = torch.zeros(batch,1024,1,capacity)
        for b in range(batch): hidden[b,:,:,:x.shape[1]] = x.transpose(1,2).unsqueeze(2)[0]*(1+0.1*b)
        valid = torch.zeros(batch,1,1,capacity); valid[...,:active] = 1
        if a.spatial_batch:
            hidden, valid = hidden.permute(2,1,0,3).contiguous(), valid.permute(2,1,0,3).contiguous()
        inputs = dict(hidden=hidden, valid=valid)
        for part in a.parts:
            root = a.output/f'{part}-s{capacity}-q{tile}-b{batch}{"h" if a.spatial_batch else ""}'
            root.mkdir(parents=True, exist_ok=True)
            module = Component(model, capacity, part, tile, a.vectorized_attention, a.native_sdpa, a.key_tile, a.slice_relative, a.head_group, a.out_chunk, a.separate_qkv, a.relative_shift, a.fused_qkv, a.native_norm, a.head_batch, a.factor_relative).eval()
            expected = module(**inputs)
            if a.vectorized_attention or a.native_sdpa or a.key_tile or a.head_group or a.relative_shift or a.fused_qkv or a.native_norm or a.head_batch or a.factor_relative:
                original = Component(model, capacity, part, 0).eval()(**inputs)
                torch.testing.assert_close(expected, original, rtol=1e-4, atol=1e-4)
            if a.spatial_batch:
                separate = torch.cat([module(hidden[:,:,b:b+1], valid[:,:,b:b+1]) for b in range(batch)], 2)
                torch.testing.assert_close(expected, separate, rtol=1e-4, atol=1e-4)
            expected.numpy().tofile(root/'expected.f32')
            specs = {}
            for name,value in inputs.items():
                value.numpy().astype(np.float16).tofile(root/(name+'.f16'))
                specs[name] = dict(path=name+'.f16',shape=list(value.shape))
            module = compress(module, inputs, 'w8a16')
            ep = torch.export.export(module, tuple(v.half() for v in inputs.values())).run_decompositions(get_decomp_table())
            sdpa_nodes = sum('scaled_dot_product_attention' in str(n.target) for n in ep.graph.nodes)
            norm_nodes = sum('native_layer_norm' in str(n.target) for n in ep.graph.nodes)
            if a.native_sdpa: assert sdpa_nodes == 1, sdpa_nodes
            if a.native_norm: assert norm_nodes > 0, norm_nodes
            converter = TorchConverter()
            converter.add_exported_program(ep, entrypoint_name='main', input_names=list(inputs), output_names=['output'])
            program = converter.to_coreai(); program.optimize(); program.save_asset(root/'model.aimodel')
            d, n = 1024, capacity
            ff = 4*n*d*4096
            attn = 8*n*d*d+6*n*n*d
            conv = 2*n*(3*d*d+9*d)
            flops = {'ff1':ff,'attention':attn,'conv':conv,'block':2*ff+attn+conv,
                'qkv':6*n*d*d, 'relative_raw':2*n*d*d+2*n*(2*n-1)*d,
                'relative_gather':2*n*d*d+2*n*n*d, 'content':4*n*d*d+2*n*n*d,
                'probability':4*n*d*d+4*n*n*d, 'mix':6*n*d*d+6*n*n*d,
                'output':2*n*d*d}[part]*batch
            # Keep useful work comparable across equivalent algorithms. The
            # factored sinusoidal path deliberately performs extra arithmetic.
            authored_flops = flops
            if a.factor_relative and part in ('attention', 'block'):
                authored_flops += (2*n*d*d+14*n*n*d)*batch
            elif part in ('attention', 'block', 'relative_gather', 'probability', 'mix'):
                authored_flops += 2*n*(n-1)*d*batch
            if a.key_tile:
                authored_flops = None  # Depends on repeated/sliced relative projections.
            manifest = dict(asset=str(root/'model.aimodel'), inputs=specs, expected='expected.f32',
                active_positions=active,output_shape=list(expected.shape),flops=flops,
                authored_dense_flops=authored_flops,
                flops_scope='Useful original dense work (only retained relative scores); factored sinusoidal authoring performs extra arithmetic. Neither count measures compiler-executed work.',
                native_sdpa=a.native_sdpa, sdpa_nodes=sdpa_nodes,
                query_tile=tile, key_tile=a.key_tile, spatial_batch=a.spatial_batch,
                vectorized_attention=a.vectorized_attention, slice_relative=a.slice_relative,
                relative_shift=a.relative_shift, fused_qkv=a.fused_qkv,
                native_norm=a.native_norm, native_norm_nodes=norm_nodes, head_batch=a.head_batch,
                factor_relative=a.factor_relative)
            if a.head_group:
                manifest['head_group'] = a.head_group
                manifest['scratch_estimate'] = estimate(capacity,tile,a.head_group,a.out_chunk,a.separate_qkv)
                manifest['out_chunk'] = a.out_chunk
                manifest['separate_qkv'] = a.separate_qkv
            (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print(root,flush=True)


if __name__ == '__main__': main()
