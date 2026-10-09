"""Unmodified Kyutai CPU control, including its native chunking and decoder worker."""
import argparse,json,resource,sys,time,statistics
from pathlib import Path
import torch
import soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Models/Pocket'))
from reference import load,REVISION,SOURCE_REVISION

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','source','tokenizer','voice','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--language',default='english')
    p.add_argument('--text',default='Hello, this is a test of speech synthesis on the Apple Neural Engine.')
    p.add_argument('--text-file',type=Path);p.add_argument('--runs',type=int,default=5)
    a=p.parse_args();torch.set_num_threads(1)
    begin=time.perf_counter();model=load(a.checkpoint,a.source,a.tokenizer,a.language)
    state=model.get_state_for_audio_prompt(a.voice);prepare=time.perf_counter()-begin
    text=a.text_file.read_text() if a.text_file else a.text
    torch.manual_seed(42);model.generate_audio(state,'Hello world.')
    seconds=[]
    for _ in range(a.runs):
        torch.manual_seed(42);begin=time.perf_counter();pcm=model.generate_audio(state,text)
        seconds.append(time.perf_counter()-begin)
    if not torch.isfinite(pcm).all() or pcm.numel()==0:raise RuntimeError('Invalid reference audio')
    audio=pcm.numel()/24000;elapsed=statistics.median(seconds)
    sf.write(str(a.output)+'.wav',pcm.numpy(),24000,subtype='FLOAT')
    report=dict(runtime='Kyutai original PyTorch CPU',model_revision=REVISION,source_revision=SOURCE_REVISION,text=text,
                preparation_seconds=prepare,seconds=seconds,median_seconds=elapsed,audio_seconds=audio,rtfx=audio/elapsed,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(f'{audio:.3f}s audio in {elapsed:.3f}s: {audio/elapsed:.1f}x',flush=True)

if __name__=='__main__':main()
