"""Official released ONNX control, CPU-only, same already prepared Misaki IPA."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--fp32',action='store_true')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--runs',type=int,default=5)
    p.add_argument('--plan',type=Path)
    args=p.parse_args();vocab=json.loads((args.checkpoint/'config.json').read_text())['vocab']
    reference=json.loads(args.reference.read_text());phonemes=reference['phonemes']
    options=ort.SessionOptions();options.intra_op_num_threads=args.threads;options.inter_op_num_threads=1
    start=time.perf_counter()
    path=args.checkpoint/'onnx'/('paradee.onnx' if args.fp32 else 'paradee_int8.onnx')
    session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider']);prepare=time.perf_counter()-start
    def synth(ps):
        ids=[0,*[vocab[c] for c in ps],0]
        if len(ids)>512:raise ValueError('Refusing to truncate reference input')
        pcm=session.run(None,dict(input_ids=np.array([ids],dtype=np.int64),speed=np.ones(1,dtype=np.float32)))[0][0]
        if not np.isfinite(pcm).all() or not len(pcm):raise RuntimeError('Invalid reference audio')
        return pcm
    synth(phonemes)
    times=[];records=[];samples=0
    if args.plan:
        rows=json.loads(args.plan.read_text())['chunks'];start=time.perf_counter()
        with sf.SoundFile(str(args.output)+'.wav',mode='w',samplerate=24000,channels=1,subtype='FLOAT') as file:
            for i,row in enumerate(rows):
                begin=time.perf_counter();pcm=synth(row['phonemes']);elapsed=time.perf_counter()-begin
                times.append(elapsed);samples+=len(pcm);file.write(pcm)
                records.append(dict(index=i,seconds=elapsed,samples=len(pcm)))
                if (i+1)%25==0 or i+1==len(rows):print(f'ORT {i+1}/{len(rows)} {samples/24000:.1f}s audio in {sum(times):.2f}s',flush=True)
        elapsed=sum(times);wall=time.perf_counter()-start
    else:
        for _ in range(args.runs):
            start=time.perf_counter();pcm=synth(phonemes);times.append(time.perf_counter()-start)
        elapsed=statistics.median(times);samples=len(pcm);wall=elapsed
        sf.write(str(args.output)+'.wav',pcm,24000,subtype='FLOAT')
    report=dict(runtime='released ONNX Runtime CPU',version=ort.__version__,precision='fp32' if args.fp32 else 'weight-int8',
                threads=args.threads,model_bytes=path.stat().st_size,preparation_seconds=prepare,seconds=times,
                synthesis_seconds=elapsed,audio_seconds=samples/24000,rtfx=(samples/24000)/elapsed,wall_seconds_with_wav=wall,
                maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,chunks=records)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{samples/24000:.3f}s audio in {elapsed:.3f}s: {report["rtfx"]:.1f}x',flush=True)


if __name__=='__main__':main()
