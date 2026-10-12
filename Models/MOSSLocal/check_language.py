"""Independent MLX control using the converted global weights and native prompt."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--math-dtype',choices=['float16','float32'],default='float16')
    a=p.parse_args(); mx.set_cache_limit(64*1024**2)
    manifest=json.loads((a.model/'mapped-weights.json').read_text())
    weights={}
    for name,spec in manifest['tensors'].items():
        value=np.memmap(a.model/'weights.bin',mode='r',dtype=spec['dtype'],offset=spec['offset'],shape=tuple(spec['shape']))
        weights[name]=mx.array(value)
        if a.math_dtype == 'float32' and weights[name].dtype == mx.float16:
            weights[name]=weights[name].astype(mx.float32)
        mx.eval(weights[name])
    def dense(name,x):
        return mx.quantized_matmul(x,weights[name+'.weight'],weights[name+'.scales'],weights[name+'.biases'],group_size=64,bits=4)
    fixture=mx.load(str(a.fixture/'language.safetensors'))
    rows=fixture['rows']; b,t,_=rows.shape
    def embedding(name,ids):
        return mx.dequantize(weights[name+'.weight'][ids],weights[name+'.scales'][ids],weights[name+'.biases'][ids],group_size=64,bits=4)
    x=embedding('embedding',rows[:,:,0])
    for i in range(12):
        ids=rows[:,:,i+1]; valid=ids<1024
        x=x+weights[f'audio_embeddings.{i}.weight'][mx.where(valid,ids,0)]*valid[:,:,None]
    x=x/8
    mask=mx.arange(t)[None,:]<=mx.arange(t)[:,None]
    for i in range(36):
        n=f'layer.{i}.'
        h=dense(n+'qkv',mx.fast.rms_norm(x,weights[n+'norm1'],1e-6/64))
        q=mx.fast.rms_norm(h[:,:,:4096].reshape(b,t,32,128),weights[n+'qNorm'],1e-6).transpose(0,2,1,3)
        k=mx.fast.rms_norm(h[:,:,4096:5120].reshape(b,t,8,128),weights[n+'kNorm'],1e-6).transpose(0,2,1,3)
        v=h[:,:,5120:].reshape(b,t,8,128).transpose(0,2,1,3)
        q=mx.fast.rope(q,128,traditional=False,base=1000000,scale=1,offset=0)
        k=mx.fast.rope(k,128,traditional=False,base=1000000,scale=1,offset=0)
        attended=mx.fast.scaled_dot_product_attention(q,k,v,scale=1/np.sqrt(128),mask=mask)
        x=x+dense(n+'out',attended.transpose(0,2,1,3).reshape(b,t,4096))
        gu=dense(n+'gateUp',mx.fast.rms_norm(x,weights[n+'norm2'],1e-6/64))
        gate=gu[:,:,:9728]; up=gu[:,:,9728:]
        x=x+dense(n+'down',(gate*mx.sigmoid(gate))*(up/256))
        mx.eval(x)
    hidden=mx.fast.rms_norm(x,weights['finalNorm'],1e-6/64)[:,-1:]
    target=fixture['global_hidden'][:,-1:]
    error=mx.sqrt(mx.sum((hidden.astype(mx.float32)-target)**2)/mx.sum(target**2)).item()
    destination='mlx-global.safetensors' if a.math_dtype == 'float16' else 'mlx-global-fp32.safetensors'
    mx.save_safetensors(str(a.fixture/destination),{'hidden':hidden})
    print(json.dumps({'math_dtype':a.math_dtype,'mlx_vs_upstream_relative_rms':error}))


if __name__=='__main__':main()
