"""Official Kokoro CPU/MPS baseline with identical phonemes and voice styles."""
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1'
import argparse,json,statistics,sys,time,resource
from pathlib import Path
import torch,soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models'/'Kokoro'))
from reference import load,voice,phonemize,REPOSITORY,REVISION

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--runs',type=int,default=5)
    a=p.parse_args();torch.set_num_threads(a.threads)
    r=json.loads(a.reference.read_text());ps=r['phonemes']
    began=time.perf_counter();model=load(a.checkpoint).to(a.device)
    style=voice(a.checkpoint,'af_heart',ps).to(a.device)
    load_time=time.perf_counter()-began
    torch.manual_seed(42);result=model(ps,style,return_output=True)
    times=[]
    for _ in range(a.runs):
        torch.manual_seed(42)
        start=time.perf_counter();result=model(ps,style,return_output=True)
        if a.device=='mps':torch.mps.synchronize()
        times.append(time.perf_counter()-start)
    audio=result.audio.numpy();duration=len(audio)/24000
    sf.write(str(a.output)+'.wav',audio,24000,subtype='FLOAT')
    memory=dict(maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if a.device=='mps':memory.update(mps_active_bytes=torch.mps.current_allocated_memory(),mps_driver_bytes=torch.mps.driver_allocated_memory())
    report=dict(repository=REPOSITORY,revision=REVISION,device=a.device,precision='fp32',threads=a.threads,
        load_seconds=load_time,seconds=times,median_seconds=statistics.median(times),audio_seconds=duration,
        rtfx=duration/statistics.median(times),memory=memory,token_durations=result.pred_dur.tolist(),phonemes=ps)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':main()
