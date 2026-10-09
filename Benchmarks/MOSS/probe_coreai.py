"""Explicit public Core AI single-layer accuracy, memory and timing control."""
import os
os.environ['USE_OS_COREAI']='1'
import argparse
import asyncio
import ctypes
import json
from pathlib import Path
import statistics
import time


async def main():
    import numpy as np
    from coreai.runtime import AIModel,ComputeUnitKind,SpecializationOptions,NDArray
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--device',choices=['ane','gpu','cpu'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--ready-file',type=Path)
    p.add_argument('--release-file',type=Path)
    p.add_argument('--signpost-library',type=Path)
    p.add_argument('--memory-library',type=Path)
    a=p.parse_args();config=json.loads((a.model/'probe.json').read_text())
    signs=ctypes.CDLL(str(a.signpost_library)) if a.signpost_library else None
    sampler=None
    if a.memory_library:
        from memory import MemorySampler
        sampler=MemorySampler(a.memory_library)
    options=SpecializationOptions.cpu_only() if a.device=='cpu' else SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine() if a.device=='ane' else ComputeUnitKind.gpu())
    print('Preparing',a.device,flush=True);start=time.perf_counter()
    model=await AIModel.load(str(a.model/'language.aimodel'),specialization_options=options)
    function=model.load_function('main');prep=time.perf_counter()-start
    print('Prepared in',prep,flush=True)
    inputs={name:NDArray(np.fromfile(a.model/'fixture'/(name+'.f16'),dtype=np.float16).reshape(shape))
            for name,shape in config['inputs'].items()}
    output=await function(inputs=inputs)
    if a.ready_file:
        a.ready_file.write_text(str(os.getpid()))
        deadline=time.monotonic()+180
        while a.release_file and not a.release_file.exists():
            if time.monotonic()>deadline:raise TimeoutError('Recording release was not received')
            await asyncio.sleep(.02)
    times=[]
    for _ in range(a.runs):
        if signs:signs.moss_prediction_begin()
        start=time.perf_counter();output=await function(inputs=inputs);times.append(time.perf_counter()-start)
        if signs:signs.moss_prediction_end()
    actual=output['hidden'].numpy().astype(np.float32)[...,:config['active_positions']].transpose(0,3,2,1)[:,:,0]
    expected=np.fromfile(a.model/'fixture/expected.f32',dtype=np.float32).reshape(config['expected_shape'])
    rms=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    report=dict(device_preference=a.device,preparation_seconds=prep,times_seconds=times,
                median_seconds=statistics.median(times),relative_rms=rms,finite=bool(np.isfinite(actual).all()),
                config=config)
    if sampler:report['memory_peak']=sampler.finish()
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
