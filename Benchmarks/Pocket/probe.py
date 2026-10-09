"""Direct public Core AI predictions against original-author fixtures."""
import os
os.environ['USE_OS_COREAI']='1'
import argparse,asyncio,json,time,statistics
from pathlib import Path
import numpy as np
from coreai.runtime import AIModel,ComputeUnitKind,SpecializationOptions,NDArray

async def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['ane','gpu','cpu'],default='ane')
    p.add_argument('--stage',choices=['language','codec'])
    p.add_argument('--save-outputs',type=Path)
    a=p.parse_args();ref=json.loads((a.model/'reference.json').read_text());rows=[]
    options=SpecializationOptions.cpu_only() if a.device=='cpu' else SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine() if a.device=='ane' else ComputeUnitKind.gpu())
    for asset in dict.fromkeys(row['asset'] for row in ref['stages']):
        if a.stage and a.stage!=asset:continue
        begin=time.perf_counter();print('Preparing',asset,a.device,flush=True)
        model=await AIModel.load(str(a.model/(asset+'.aimodel')),specialization_options=options)
        prep=time.perf_counter()-begin;print('Prepared',asset,prep,flush=True)
        for row in ref['stages']:
            if row['asset']!=asset:continue
            function=model.load_function(row['function'])
            inputs={k:NDArray(np.fromfile(a.model/'fixture'/s['path'],np.float16).reshape(s['shape'])) for k,s in row['inputs'].items()}
            result=await function(inputs=inputs);times=[]
            for _ in range(5):
                begin=time.perf_counter();result=await function(inputs=inputs);times.append(time.perf_counter()-begin)
            errors={}
            for key,spec in row['outputs'].items():
                actual=result[key].numpy().astype(np.float32)
                if a.save_outputs:
                    a.save_outputs.mkdir(parents=True,exist_ok=True)
                    actual.tofile(a.save_outputs/(asset+'-'+row['function']+'-'+key+'.f32'))
                expected=np.fromfile(a.model/'fixture'/spec['path'],np.float32).reshape(spec['shape'])
                if 'active_positions' in spec:actual=actual[...,:spec['active_positions']];expected=expected[...,:spec['active_positions']]
                if not np.isfinite(actual).all():raise RuntimeError('Nonfinite output '+key)
                errors[key]=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-10))
            out=dict(asset=asset,function=row['function'],device_preference=a.device,preparation_seconds=prep,
                     seconds=times,median_seconds=statistics.median(times),relative_rms=errors)
            print(out,flush=True);rows.append(out)
            a.output.write_text(json.dumps(rows,indent=2)+'\n')
        del function,model

if __name__=='__main__':asyncio.run(main())
