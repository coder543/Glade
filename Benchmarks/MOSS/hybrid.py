"""Experimental MOSS TTS CLI: optimized GPU language + ANE Core AI codec."""
import os
os.environ['USE_OS_COREAI']='1'
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time


async def main():
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_control import load_control
    from codec_coreai import Decoder
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models/MOSS'))
    from optimized_mlx import optimize,generate
    from mlx_audio.tts.models.moss_tts.processor import apply_de_delay_pattern
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language-model',type=Path,required=True)
    p.add_argument('--codec',type=Path,required=True)
    p.add_argument('--prompt',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-tokens',type=int,default=5000)
    p.add_argument('--memory-library',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_memory_limit(8*1024**3);mx.set_cache_limit(128*1024**2)
    sampler=None
    if a.memory_library:
        from memory import MemorySampler
        sampler=MemorySampler(a.memory_library)
    start=time.perf_counter()
    model,_=load_control(a.language_model,'rescaled-fp16',with_codec=False)
    heads=optimize(model,'rescaled-fp16')
    decoder=Decoder(a.codec)
    await decoder.prepare()
    preparation=time.perf_counter()-start
    ids=mx.array(np.load(a.prompt).astype(np.int32))
    # Warm language kernels without consuming the generation RNG or KV history.
    values=model._build_inputs_embeds(ids)
    warm=model.language_model(mx.zeros(ids.shape[:2],dtype=mx.int32),input_embeddings=values)
    mx.eval(warm);del warm,values
    mx.clear_cache();mx.random.seed(42)
    started=time.perf_counter()
    generated,steps=generate(model,heads,ids,a.max_tokens,
        progress=lambda step,seconds:print('Generated position',step,'last call',round(seconds*1000,2),'ms',flush=True))
    language_seconds=time.perf_counter()-started
    _,sequence=generated[0]
    codes=np.array(apply_de_delay_pattern(sequence[:,1:]))
    codes=codes[np.any(codes!=1024,axis=1)].astype(np.int32)
    codec_start=time.perf_counter();waveform,stages=await decoder.decode(codes)
    codec_seconds=time.perf_counter()-codec_start
    total=time.perf_counter()-started
    sf.write(a.output/'generated.wav',waveform,24000,subtype='FLOAT')
    np.save(a.output/'audio-codes.npy',codes)
    report=dict(runtime='optimized MLX GPU language + public Core AI ANE codec',
        language_precision='W4A16, W8 audio heads, residual scale 8',codec_precision='W16A16',
        preparation_seconds=preparation,generation_seconds=language_seconds,codec_seconds=codec_seconds,
        synthesis_seconds=total,audio_seconds=len(waveform)/24000,rtfx=(len(waveform)/24000)/total,
        code_frames=len(codes),positions=sequence.shape[0],step_times_seconds=steps,codec_stages_seconds=stages,
        peak_mlx_allocated_bytes=mx.get_peak_memory())
    if sampler:report['memory_peak']=sampler.finish()
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['step_times_seconds','codec_stages_seconds']},indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
