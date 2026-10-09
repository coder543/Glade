"""Complete causal MOSS codec experiment using public Core AI prediction.

CPU boundary projections retain original FP32 weights. Every decoder layer
retains its native ten-second history across chunks; padded positions never
enter the persistent cache.
"""
import os
os.environ['USE_OS_COREAI']='1'
import argparse
import asyncio
import ctypes
import json
from pathlib import Path
import statistics
import time
import numpy as np


class Resources:
    def __init__(self,path):
        from safetensors.numpy import load_file
        self.state=load_file(str(path))

    def weight(self,name):
        state=self.state
        if name+'.weight' in state:return state[name+'.weight']
        v=state[name+'.parametrizations.weight.original1']
        g=state[name+'.parametrizations.weight.original0']
        return g*v/np.sqrt((v*v).sum(tuple(range(1,v.ndim)),keepdims=True))

    def latent(self,codes):
        total=np.zeros((512,len(codes)),dtype=np.float32)
        for i in range(32):
            name=f'quantizer.quantizers.{i}'
            book=self.state[name+'.codebook.weight'][codes[:,i]]
            # LFQ normalizes during encoder nearest-code selection. Decoder
            # lookup uses the learned vectors directly, including their scale.
            total+=self.weight(name+'.out_proj')[:,:,0]@book.T+self.state[name+'.out_proj.bias'][:,None]
        return self.weight('quantizer.output_proj')[:,:,0]@total+self.state['quantizer.output_proj.bias'][:,None]

    def project(self,hidden,stage,role):
        name=f'decoder.{stage}.{role}_proj'
        return self.state[name+'.weight']@hidden if name+'.weight' in self.state else hidden


class Decoder:
    def __init__(self,path,device='ane',signs=None):
        self.path=path;self.metadata=json.loads((path/'metadata.json').read_text())
        self.resources=Resources(path/'resources.safetensors')
        self.functions={};self.models=[];self.device=device;self.signs=signs

    async def prepare(self):
        from coreai.runtime import AIModel,ComputeUnitKind,SpecializationOptions
        options=SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine() if self.device=='ane' else ComputeUnitKind.gpu())
        for row in self.metadata['groups']:
            start=time.perf_counter()
            model=await AIModel.load(str(self.path/(row['name']+'.aimodel')),specialization_options=options)
            self.models.append(model);self.functions[row['name']]=model.load_function('main')
            print('Prepared',row['name'],round(time.perf_counter()-start,3),'seconds',flush=True)

    async def decode(self,codes):
        from coreai.runtime import NDArray
        caches={row['name']:(np.zeros((1,row['channels']*4,1,row['cache_capacity']),np.float16),
                             np.zeros((1,row['channels']*4,1,row['cache_capacity']),np.float16),0)
                for row in self.metadata['groups']}
        offsets={stage:0 for stage in [0,2,4,6]}
        outputs=[];timings={};block=self.metadata['chunk_frames']
        for begin in range(0,len(codes),block):
            current=codes[begin:begin+block];hidden=self.resources.latent(current)
            for stage in [0,2,4,6]:
                hidden=self.resources.project(hidden,stage,'input')
                valid=hidden.shape[1];offset=offsets[stage]
                for row in [r for r in self.metadata['groups'] if r['stage']==stage]:
                    keys,values,used=caches[row['name']]
                    t,c,capacity=row['positions'],row['channels'],row['cache_capacity']
                    angle=(np.arange(t,dtype=np.float32)+offset)[:,None]*np.exp(
                        np.arange(32,dtype=np.float32)*(-np.log(10000)*2/64))[None]
                    cosine=np.tile(np.cos(angle),(1,2)).T[None,:,None].astype(np.float16)
                    sine=np.tile(np.sin(angle),(1,2)).T[None,:,None].astype(np.float16)
                    key_positions=np.concatenate([np.arange(capacity)+offset-used,np.arange(t)+offset])
                    good=np.concatenate([np.arange(capacity)<used,np.arange(t)<valid])
                    delta=(np.arange(t)+offset)[None]-key_positions[:,None]
                    mask=np.where(good[:,None] & (delta>=0) & (delta<row['window']),0.,-40000.)[None,:,None].astype(np.float16)
                    packed=np.pad(hidden.astype(np.float16),((0,0),(0,t-valid)))[None,:,None]
                    inputs={name:NDArray(value) for name,value in dict(hidden=packed,cos=cosine,sin=sine,
                        mask=mask,keys=keys,values=values).items()}
                    if self.signs:self.signs.moss_prediction_begin()
                    start=time.perf_counter();result=await self.functions[row['name']](inputs=inputs)
                    timings.setdefault(row['name'],[]).append(time.perf_counter()-start)
                    if self.signs:self.signs.moss_prediction_end()
                    hidden=result['hidden'].numpy()[0,:,0,:valid].astype(np.float32)
                    count=min(row['window'],used+valid)
                    for cache,name in [(keys,'next_keys'),(values,'next_values')]:
                        added=result[name].numpy()[...,:valid]
                        joined=np.concatenate([cache[...,:used],added],-1)[...,-count:]
                        cache.fill(0);cache[...,:count]=joined
                    caches[row['name']]=(keys,values,count)
                hidden=self.resources.project(hidden,stage,'output')
                patch=240 if stage==6 else 2
                hidden=hidden.reshape(hidden.shape[0]//patch,patch,hidden.shape[1]).transpose(0,2,1).reshape(hidden.shape[0]//patch,-1)
                offsets[stage]+=valid
            outputs.append(hidden[0])
        return np.concatenate(outputs),timings


async def main():
    import soundfile as sf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--codes',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['ane','gpu'],default='ane')
    p.add_argument('--runs',type=int,default=3)
    p.add_argument('--memory-library',type=Path)
    p.add_argument('--signpost-library',type=Path)
    p.add_argument('--ready-file',type=Path)
    p.add_argument('--release-file',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    signs=ctypes.CDLL(str(a.signpost_library)) if a.signpost_library else None
    sampler=None
    if a.memory_library:
        from memory import MemorySampler
        sampler=MemorySampler(a.memory_library)
    decoder=Decoder(a.model,a.device,signs)
    start=time.perf_counter();await decoder.prepare();preparation=time.perf_counter()-start
    codes=np.load(a.codes).astype(np.int32)
    waveform,timings=await decoder.decode(codes)
    if a.ready_file:
        a.ready_file.write_text(str(os.getpid()))
        while a.release_file and not a.release_file.exists():await asyncio.sleep(.02)
    times=[]
    for _ in range(a.runs):
        start=time.perf_counter();waveform,timings=await decoder.decode(codes);times.append(time.perf_counter()-start)
    sf.write(a.output/'teacher.wav',waveform,24000,subtype='FLOAT')
    error=None
    if a.reference:
        target,_=sf.read(a.reference,dtype='float32')
        assert target.shape==waveform.shape,(target.shape,waveform.shape)
        error=float(np.linalg.norm(waveform-target)/np.linalg.norm(target))
    report=dict(device_preference=a.device,preparation_seconds=preparation,times_seconds=times,
        median_seconds=statistics.median(times),audio_seconds=len(waveform)/24000,
        rtfx=(len(waveform)/24000)/statistics.median(times),waveform_relative_rms=error,groups=timings)
    if sampler:report['memory_peak']=sampler.finish()
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
