"""Explicit numerical replay of streaming export fixtures through public Core ML.

This loads/compiles and predicts real models. Coordinate it sequentially with
other model measurements. It records source-authoring conversion error without
claiming device placement, transcript accuracy or performance qualification.
"""
import argparse
import gc
import json
from pathlib import Path
import coremltools as ct
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--compiled-directory',type=Path,help='Optional precompiled macOS .mlmodelc packages')
    parser.add_argument('--step',type=int,action='append',help='Fixture step indices; default0 and5 (history rollover)')
    parser.add_argument('--compute-units',choices=['cpu','cpu-and-ane','all'],default='cpu-and-ane')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    units={'cpu':ct.ComputeUnit.CPU_ONLY,'cpu-and-ane':ct.ComputeUnit.CPU_AND_NE,'all':ct.ComputeUnit.ALL}[args.compute_units]
    metadata=json.loads((args.bundle/'metadata.json').read_text())
    assert metadata['format']=='nemotron-rnnt-streaming-coreml-v1'
    steps=args.step or [0,5]
    names=['subsampling_first','subsampling_subsequent']+metadata['encoder_stage_names']
    rows=[]
    for name in names:
        fixtures=[(step,args.bundle/'fixtures'/str(step)/name) for step in steps
            if (args.bundle/'fixtures'/str(step)/name/'fixtures.json').exists()]
        if not fixtures:
            continue
        print('Loading',name,flush=True)
        model=(ct.models.CompiledMLModel(str(args.compiled_directory/(name+'.mlmodelc')),compute_units=units)
            if args.compiled_directory else ct.models.MLModel(str(args.bundle/(name+'.mlpackage')),compute_units=units))
        for step,directory in fixtures:
            spec=json.loads((directory/'fixtures.json').read_text())
            inputs={key:np.fromfile(directory/value,dtype=np.float32).reshape(spec['input_shapes'][key]).astype(np.float16)
                for key,value in spec['inputs'].items()}
            predicted=model.predict(inputs)
            outputs={}
            for key,value in spec['outputs'].items():
                expected=np.fromfile(directory/value['file'],dtype=np.float32).reshape(value['shape'])
                actual=np.asarray(predicted[key],dtype=np.float32)
                assert actual.shape==expected.shape,(name,key,actual.shape,expected.shape)
                assert np.isfinite(actual).all(),(name,key,'nonfinite')
                error=actual-expected
                outputs[key]=dict(relative_rms=float(np.linalg.norm(error)/max(float(np.linalg.norm(expected)),1e-10)),
                    max_absolute_error=float(np.max(np.abs(error))),rms_error=float(np.sqrt(np.mean(error*error))))
            row=dict(stage=name,step=step,outputs=outputs)
            rows.append(row)
            print(json.dumps(row),flush=True)
        del model; gc.collect()
    assert rows,'No selected fixtures'
    args.output.write_text(json.dumps(dict(repository=metadata['repository'],revision=metadata['revision'],
        precision=metadata['precision'],compute_units=args.compute_units,coremltools=ct.__version__,fixtures=rows,
        authoring_source_parity=json.loads((args.bundle/'reference.json').read_text())['authoring_steps'],
        scope='Core ML conversion error against FP32 stage fixtures; stage authoring independently agrees with source across cache rollover. Hardware placement and whole-recording transcripts are separate checks.'),indent=2)+'\n')


if __name__=='__main__':
    main()
