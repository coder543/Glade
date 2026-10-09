"""Whole original-code waveform control with explicit decoder activation type."""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_control import load_codec
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--activation',choices=['fp32','fp16'],default='fp16')
    p.add_argument('--runs',type=int,default=5)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_memory_limit(4*1024**3);mx.set_cache_limit(128*1024**2)
    start=time.perf_counter();codec=load_codec(a.model);preparation=time.perf_counter()-start
    codes=mx.array(np.load(a.fixture/'audio-codes.npy').astype(np.int32))
    def decode():
        if a.activation=='fp32':return codec.decode_audio_codes(codes)
        lengths=mx.array([codes.shape[0]],dtype=mx.int32)
        audio=codec.quantizer.decode_codes(codes.T[:,None]).astype(mx.float16)
        for module in codec.decoder:audio,lengths=module(audio,lengths)
        audio,lengths=codec._restore_channels_from_codec(audio,lengths)
        return audio[0,:,:int(lengths.item())].T.astype(mx.float32)
    waveform=decode();mx.eval(waveform)
    times=[]
    for _ in range(a.runs):
        start=time.perf_counter();waveform=decode();mx.eval(waveform);times.append(time.perf_counter()-start)
    waveform=np.array(waveform).reshape(-1)
    target,_=sf.read(a.fixture/'reference.wav',dtype='float32')
    assert waveform.shape==target.shape
    error=float(np.linalg.norm(waveform-target)/np.linalg.norm(target))
    sf.write(a.output/'teacher.wav',waveform,24000,subtype='FLOAT')
    report=dict(runtime='MLX 0.32.3 / MLX-Audio 0.5.8',weight_dtype='FP16',activation_dtype=a.activation,
                preparation_seconds=preparation,times_seconds=times,median_seconds=statistics.median(times),
                audio_seconds=len(waveform)/24000,relative_rms=error,
                peak_mlx_allocated_bytes=mx.get_peak_memory())
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
