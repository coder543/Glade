# Projection/attention structure adapted from Apache-2.0 MLX-Audio and its
# Apple-authored Qwen3 implementation. OpenMOSS supplies the generation policy.
"""MOSS-specific GPU experiments, preserving delayed codebook semantics.

Projection fusion does not requantize weights. In audio mode the native text
mask leaves two control tokens; their rows suffice for the same distribution.
"""
import mlx.core as mx
import mlx.nn as nn


def merge(projections):
    first=projections[0]
    assert all((p.bits,p.group_size,p.mode)==(first.bits,first.group_size,first.mode) for p in projections)
    result=nn.QuantizedLinear(first.weight.shape[1]*(32//first.bits),
        sum(p.weight.shape[0] for p in projections),bias=False,
        group_size=first.group_size,bits=first.bits,mode=first.mode)
    result.weight=mx.concatenate([p.weight for p in projections])
    result.scales=mx.concatenate([p.scales for p in projections])
    result.biases=mx.concatenate([p.biases for p in projections])
    mx.eval(result.weight,result.scales,result.biases)
    return result


class Attention(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.qkv=merge([source.q_proj,source.k_proj,source.v_proj])
        self.q_norm,self.k_norm,self.rope,self.o_proj=source.q_norm,source.k_norm,source.rope,source.o_proj
        self.n_heads,self.n_kv_heads,self.head_dim,self.scale=source.n_heads,source.n_kv_heads,source.q_norm.weight.shape[0],source.scale

    def __call__(self,x,mask=None,cache=None):
        b,t,_=x.shape
        qkv=self.qkv(x)
        qwidth,kwidth=self.n_heads*self.head_dim,self.n_kv_heads*self.head_dim
        q,k,v=mx.split(qkv,[qwidth,qwidth+kwidth],axis=-1)
        q=self.q_norm(q.reshape(b,t,self.n_heads,self.head_dim)).transpose(0,2,1,3)
        k=self.k_norm(k.reshape(b,t,self.n_kv_heads,self.head_dim)).transpose(0,2,1,3)
        v=v.reshape(b,t,self.n_kv_heads,self.head_dim).transpose(0,2,1,3)
        if cache is None:q,k=self.rope(q),self.rope(k)
        else:
            q,k=self.rope(q,offset=cache.offset),self.rope(k,offset=cache.offset)
            k,v=cache.update_and_fetch(k,v)
        from mlx_audio.lm.models.base import scaled_dot_product_attention
        result=scaled_dot_product_attention(q,k,v,cache=cache,scale=self.scale,mask=mask)
        return self.o_proj(result.transpose(0,2,1,3).reshape(b,t,-1))


class MLP(nn.Module):
    def __init__(self,source,scaled=False):
        super().__init__()
        self.gate_up=merge([source.gate_proj,source.up_proj])
        self.down_proj=source.down_proj
        self.scaled=scaled

    def __call__(self,x):
        gate,up=mx.split(self.gate_up(x),2,axis=-1)
        if self.scaled:up=up/256
        return self.down_proj(nn.silu(gate)*up)


class Heads(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.audio=merge(model.lm_heads[1:])
        source=model.lm_heads[0]
        self.control=nn.QuantizedLinear(source.weight.shape[1]*(32//source.bits),2,bias=False,
            group_size=source.group_size,bits=source.bits,mode=source.mode)
        indices=mx.array([model.config.audio_assistant_gen_slot_token_id,model.config.audio_assistant_delay_slot_token_id])
        self.control.weight=source.weight[indices]
        self.control.scales=source.scales[indices]
        self.control.biases=source.biases[indices]
        mx.eval(self.control.parameters())
        self.full_text=source
        # The concatenated projection owns the original packed rows now.
        model.lm_heads=[source]


def optimize(model,activation):
    for layer in model.language_model.layers:
        layer.self_attn=Attention(layer.self_attn)
        layer.mlp=MLP(layer.mlp,scaled=activation in ['scaled-fp16','rescaled-fp16'])
        mx.clear_cache()
    return Heads(model)


def generate(model,heads,input_ids,max_new_tokens=5000,progress=None):
    from mlx_audio.tts.models.moss_tts.sampling import sample_token
    c=model.config;nq=c.n_vq
    cache=model.make_cache()
    current=input_ids
    generated=[input_ids]
    audio_length=0;delay=None;is_audio=False
    last=int(input_ids[0,-1,0].item())
    original=[int(v) for v in input_ids[0,:,0].tolist()]
    starts=[i for i,v in enumerate(original) if v==c.audio_start_token_id]
    if last in [c.audio_start_token_id,c.audio_assistant_gen_slot_token_id] and starts:
        is_audio=True;audio_length=len(original)-starts[-1]
    timings=[]
    import time
    for step in range(max_new_tokens):
        start=time.perf_counter()
        embedding=model._build_inputs_embeds(current)
        hidden=model.language_model(mx.zeros(current.shape[:2],dtype=mx.int32),cache=cache,input_embeddings=embedding)[:,-1:]
        if delay is not None and delay<nq:token=c.audio_assistant_delay_slot_token_id
        elif delay==nq:
            token=c.audio_end_token_id;is_audio=False
        elif is_audio:
            logits=heads.control(hidden)[:,0]/1.5
            if step==0:logits=logits.at[:,1].add(-mx.inf)
            selected=sample_token(logits,top_p=1.,top_k=50)
            mx.eval(selected)
            token=[c.audio_assistant_gen_slot_token_id,c.audio_assistant_delay_slot_token_id][int(selected.item())]
        else:
            logits=heads.full_text(hidden)[:,0]/1.5
            blocked=[c.pad_token_id,c.audio_assistant_gen_slot_token_id,c.audio_assistant_delay_slot_token_id,c.audio_end_token_id]
            if step<=nq:blocked.append(c.im_end_token_id)
            logits=model._set_logits_to_neg_inf(logits,blocked)
            selected=sample_token(logits,top_p=1.,top_k=50)
            mx.eval(selected);token=int(selected.item())
        if token==c.audio_start_token_id:is_audio=True
        active=[i for i in range(nq) if audio_length>i and (delay is None or i>delay-1)]
        next_audio=mx.full((1,nq),c.audio_pad_code,dtype=mx.int32)
        if active:
            logits=heads.audio(hidden)[0,0].reshape(nq,c.audio_vocab_size+1)
            selected=sample_token(logits[mx.array(active),:c.audio_vocab_size]/1.7,top_p=.8,top_k=25)
            next_audio=next_audio.at[0,mx.array(active)].add(selected-c.audio_pad_code)
        if token in [c.audio_start_token_id,c.audio_assistant_gen_slot_token_id,c.audio_assistant_delay_slot_token_id]:audio_length+=1
        if token==c.audio_end_token_id:audio_length=0
        if delay is None and token==c.audio_assistant_delay_slot_token_id:delay=0
        if delay is not None:
            delay+=1
            if delay>nq:delay=None
        current=mx.concatenate([mx.array([[[token]]],dtype=mx.int32),next_audio[:,None]],axis=2)
        mx.eval(current);generated.append(current)
        timings.append(time.perf_counter()-start)
        if progress and step%100==0:progress(step,timings[-1])
        if token==c.im_end_token_id:break
    else:
        raise RuntimeError('MOSS generation exceeded the token budget without completing')
    last_message=max((i for i,v in enumerate(original) if v==c.im_start_token_id),default=len(original)-3)
    begin=last_message+3
    return [(len(original)-begin,mx.concatenate(generated,axis=1)[0,begin:])],timings
