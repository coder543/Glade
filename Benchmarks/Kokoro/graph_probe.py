"""Explicit Core AI stage qualification; uses Apple's OS framework delegates."""
import os
os.environ['USE_OS_COREAI'] = '1'
import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
import numpy as np
from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions, NDArray


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['text','prosody','acoustic','vocoder'])
    p.add_argument('--device', choices=['automatic','ane','gpu','cpu'], default='automatic')
    args = p.parse_args()
    reference = json.loads((args.model/'reference.json').read_text())
    metadata = json.loads((args.model/'metadata.json').read_text())
    rows = []
    for stage in reference['stages']:
        name = stage['name']
        if args.stage and name != args.stage: continue
        device = metadata['compute_units'][name] if args.device == 'automatic' else args.device
        options = SpecializationOptions.cpu_only() if device == 'cpu' else SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine() if device in ['ane', 'neural_engine'] else ComputeUnitKind.gpu())
        print('Preparing',name,flush=True)
        begin = time.perf_counter()
        model = await AIModel.load(str(args.model/(name+'.aimodel')), specialization_options=options)
        function = model.load_function('main')
        preparation = time.perf_counter()-begin
        print('Prepared',name,preparation,flush=True)
        inputs = {}
        for key, shape in stage['inputs'].items():
            integer = False
            value = np.fromfile(args.model/'fixture'/(name+'-input-'+key+('.i32' if integer else '.f16')),
                                dtype=np.int32 if integer else np.float16).reshape(shape)
            inputs[key] = NDArray(value)
        outputs = await function(inputs=inputs)
        times = []
        for _ in range(5):
            begin = time.perf_counter(); outputs = await function(inputs=inputs)
            times.append(time.perf_counter()-begin)
        errors = {}
        lengths = dict(bert=reference['tokens'],text=reference['tokens'],f0=reference['frames']*2,
                       noise=reference['frames']*2,latent=reference['frames']*2,spectrum=reference['frames']*120+1)
        for key, value in outputs.items():
            actual = value.numpy().astype(np.float32)[...,:lengths[key]].reshape(-1)
            target = np.fromfile(args.model/'fixture'/(key+'.f32'), dtype=np.float32)
            if key == 'text':
                # Stored teacher text is after its LSTM; compare CNN separately
                # in authoring, then compare LSTM outputs in the Swift benchmark.
                continue
            errors[key] = float(np.linalg.norm(actual-target)/np.linalg.norm(target))
        row = dict(stage=name, device_preference=device, preparation_seconds=preparation, seconds=times,
                   median_seconds=statistics.median(times), relative_rms=errors)
        rows.append(row); print(row,flush=True)
        del function, model
        args.output.write_text(json.dumps(dict(device_preference=args.device,stages=rows),indent=2)+'\n')


if __name__ == '__main__': asyncio.run(main())
