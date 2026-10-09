"""Explicit Mac GPU control, loaded only from the bounded local conversion."""
import argparse
import json
from pathlib import Path
import time


def load_control(path,activation='rescaled-fp16',with_codec=True):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_audio.tts.models.moss_tts.moss_tts import Model
    from mlx_audio.tts.models.moss_tts.config import ModelConfig
    from mlx_audio.codec.models.moss_audio_tokenizer.moss_audio_tokenizer import (
        MossAudioTokenizer,AudioTokenizerConfig,_sanitize_audio_tokenizer_weights)

    class ScaledMLP(nn.Module):
        def __init__(self,source):
            super().__init__()
            self.gate_proj,self.up_proj,self.down_proj=source.gate_proj,source.up_proj,source.down_proj
            # Quantized codes are unchanged by the power-of-two scale shift.
            self.down_proj.scales=self.down_proj.scales*256
            self.down_proj.biases=self.down_proj.biases*256

        def __call__(self,x):
            return self.down_proj(nn.silu(self.gate_proj(x))*(self.up_proj(x)/256))

    class ScaledLanguage(nn.Module):
        def __init__(self,source,scale=8):
            super().__init__()
            self.args,self.layers,self.norm,self.embed_tokens=source.args,source.layers,source.norm,source.embed_tokens
            self.scale=scale
            self.norm.eps/=scale*scale
            for layer in self.layers:
                layer.input_layernorm.eps/=scale*scale
                layer.post_attention_layernorm.eps/=scale*scale
                for projection in [layer.self_attn.o_proj,layer.mlp.down_proj]:
                    projection.scales=projection.scales/scale
                    projection.biases=projection.biases/scale
                layer.mlp=ScaledMLP(layer.mlp)

        def __call__(self,inputs,cache=None,input_embeddings=None):
            from mlx_audio.lm.models.base import create_attention_mask
            hidden=(self.embed_tokens(inputs) if input_embeddings is None else input_embeddings)/self.scale
            cache=[None]*len(self.layers) if cache is None else cache
            mask=create_attention_mask(hidden,cache[0])
            for layer,state in zip(self.layers,cache):hidden=layer(hidden,mask,state)
            return self.norm(hidden)

    packing=json.loads((path/'packing.json').read_text())
    config=ModelConfig.from_dict(json.loads((path/'config.json').read_text()))
    config.model_path=str(path)
    model=Model(config)
    nn.quantize(model,class_predicate=lambda name,module:packing['modules'].get(name,False))
    weights={}
    for file in sorted(path.glob('tensor-*.safetensors')):
        shard=mx.load(str(file))
        mx.eval(shard)  # Finish lazy reads before opening another file descriptor.
        weights.update(shard)
    model.load_weights(list(weights.items()),strict=True)
    del weights
    if activation=='bf16':
        model.set_dtype(mx.bfloat16)
    elif activation=='scaled-fp16':
        for layer in model.language_model.layers:layer.mlp=ScaledMLP(layer.mlp)
    elif activation=='rescaled-fp16':
        model.language_model=ScaledLanguage(model.language_model)
    mx.eval(model.parameters());model.eval()
    codec=load_codec(path) if with_codec else None
    model.audio_tokenizer=codec
    return model,codec


def load_codec(path):
    import mlx.core as mx
    from mlx_audio.codec.models.moss_audio_tokenizer.moss_audio_tokenizer import (
        MossAudioTokenizer,AudioTokenizerConfig,_sanitize_audio_tokenizer_weights)
    weights={}
    for file in sorted((path/'audio_tokenizer').glob('tensor-*.safetensors')):
        shard=mx.load(str(file));mx.eval(shard);weights.update(shard)
    weights=_sanitize_audio_tokenizer_weights(weights)
    config=AudioTokenizerConfig.from_file(path/'audio_tokenizer/config.json')
    projection_keys={key for key in weights if key.endswith(('.input_proj.weight','.output_proj.weight'))}
    codec=MossAudioTokenizer(config,projection_keys=projection_keys)
    # Generation does not use the speech encoder. Do not materialize its weights.
    codec.encoder=[]
    codec.load_weights(list(weights.items()),strict=True)
    del weights
    mx.eval(codec.parameters());codec.eval()
    return codec


def decode_wave(codec,value,activation='fp32',chunk_frames=100):
    import mlx.core as mx
    caches=[module.make_step_cache() if hasattr(module,'make_step_cache') else None for module in codec.decoder]
    chunks=[]
    for begin in range(0,value.shape[0],chunk_frames):
        current=value[begin:begin+chunk_frames]
        lengths=mx.array([current.shape[0]],dtype=mx.int32)
        audio=codec.quantizer.decode_codes(current.T[:,None].astype(mx.int32))
        audio=audio.astype(mx.float16 if activation=='fp16' else mx.float32)
        for module,cache in zip(codec.decoder,caches):
            audio,lengths=module(audio,lengths) if cache is None else module.step(audio,lengths,cache)
        audio,lengths=codec._restore_channels_from_codec(audio,lengths)
        mx.eval(audio,lengths)
        chunks.append(audio[0,:,:int(lengths.item())].T.astype(mx.float32))
    return mx.concatenate(chunks,axis=0)


def main():
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-tokens',type=int,default=5000)
    p.add_argument('--memory-library',type=Path)
    p.add_argument('--activation',choices=['fp16','scaled-fp16','rescaled-fp16','bf16'],default='bf16')
    p.add_argument('--optimized',action='store_true')
    p.add_argument('--codec-activation',choices=['fp32','fp16'],default='fp32')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_memory_limit(9*1024**3);mx.set_cache_limit(256*1024**2);mx.random.seed(42)
    sampler=None
    if a.memory_library:
        from memory import MemorySampler
        sampler=MemorySampler(a.memory_library)
    start=time.perf_counter();model,codec=load_control(a.model,a.activation)
    preparation=time.perf_counter()-start
    print('Loaded 4-bit language / FP16 decoder in',preparation,flush=True)
    ids=mx.array(np.load(a.fixture/'prompt-ids.npy').astype(np.int32))
    # Qualify against exact original embeddings, independently of quantized
    # embedding lookup and stochastic audio sampling. This also warms prefill.
    source=mx.load(str(a.fixture/'prompt-reference.safetensors'))
    embeddings=source['embeddings'].astype(mx.bfloat16 if a.activation=='bf16' else mx.float16)
    hidden=model.language_model(mx.zeros(ids.shape[:2],dtype=mx.int32),input_embeddings=embeddings)
    mx.eval(hidden)
    expected=np.array(source['final_hidden'])
    actual=np.array(hidden.astype(mx.float32))
    language_rms=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    if not np.isfinite(actual).all():raise ValueError('Non-finite quantized language output')
    print('Original-embedding prompt final-hidden relative RMS',language_rms,flush=True)
    fusion_rms=None;heads=None
    if a.optimized:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models/MOSS'))
        from optimized_mlx import optimize
        heads=optimize(model,a.activation)
        fused=model.language_model(mx.zeros(ids.shape[:2],dtype=mx.int32),input_embeddings=embeddings)
        mx.eval(fused)
        fusion_rms=float(np.linalg.norm(np.array(fused.astype(mx.float32))-actual)/np.linalg.norm(actual))
        if fusion_rms>.002:raise ValueError(f'Projection fusion changed output: {fusion_rms}')
        print('Projection fusion relative RMS',fusion_rms,flush=True)
        del fused
    del source,hidden,embeddings,actual,expected
    mx.clear_cache();mx.random.seed(42)
    # Complete source tokenized prompt; no altered normalization/template.
    start=time.perf_counter()
    step_times=None
    if a.optimized:
        from optimized_mlx import generate
        generated,step_times=generate(model,heads,ids,max_new_tokens=a.max_tokens,
            progress=lambda step,seconds:print('Generated position',step,'last call',seconds,flush=True))
    else:generated=model.generate_delay_pattern_ids(ids,max_new_tokens=a.max_tokens)
    mx.eval([sequence for _,sequence in generated]);generation=time.perf_counter()-start
    prefix,sequence=generated[0]
    from mlx_audio.tts.models.moss_tts.processor import apply_de_delay_pattern
    codes=apply_de_delay_pattern(sequence[:,1:])
    raw=np.array(codes)
    codes=mx.array(raw[np.any(raw!=1024,axis=1)])
    start=time.perf_counter()
    waveform=decode_wave(codec,codes,a.codec_activation)
    if isinstance(waveform,tuple):waveform=waveform[0]
    if isinstance(waveform,list):waveform=waveform[0]
    mx.eval(waveform);codec_seconds=time.perf_counter()-start
    audio=np.array(waveform).reshape(-1).astype(np.float32)
    np.save(a.output/'audio-codes.npy',np.array(codes))
    sf.write(a.output/'generated.wav',audio,24000,subtype='FLOAT')
    teacher=decode_wave(codec,mx.array(np.load(a.fixture/'audio-codes.npy').astype(np.int32)),a.codec_activation)
    mx.eval(teacher)
    teacher=np.array(teacher).reshape(-1).astype(np.float32)
    source_waveform,_=sf.read(a.fixture/'reference.wav',dtype='float32')
    assert teacher.shape==source_waveform.shape,(teacher.shape,source_waveform.shape)
    codec_rms=float(np.linalg.norm(teacher-source_waveform)/np.linalg.norm(source_waveform))
    sf.write(a.output/'teacher-codec.wav',teacher,24000,subtype='FLOAT')
    report=dict(runtime='MLX-Audio 0.5.8',mlx=mx.__version__,precision='language W4; audio heads W8; codec W16',activation=a.activation,
                codec_activation=a.codec_activation,
                preparation_seconds=preparation,generation_seconds=generation,codec_seconds=codec_seconds,
                audio_seconds=len(audio)/24000,rtfx=(len(audio)/24000)/(generation+codec_seconds),
                positions=int(sequence.shape[0]),code_frames=int(codes.shape[0]),prefix_positions=int(prefix),
                peak_mlx_allocated_bytes=mx.get_peak_memory(),active_mlx_bytes=mx.get_active_memory(),
                cache_mlx_bytes=mx.get_cache_memory(),seed=42,
                teacher_codec_relative_rms=codec_rms,
                teacher_prompt_final_hidden_relative_rms=language_rms,
                optimized=a.optimized,projection_fusion_relative_rms=fusion_rms,
                step_times_seconds=step_times,
                source='Exact original reference prompt IDs; native delay generation defaults')
    if sampler:report['memory_peak']=sampler.finish()
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
