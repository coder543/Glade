"""Explicit native Transformers/MPS reference on complete, contiguous audio."""
import argparse, json, time
from pathlib import Path
import soundfile as sf
import torch
from reference import load, inputs, REPOSITORY, REVISION


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','processor','output']:
        p.add_argument('--'+name,type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--audio',type=Path); group.add_argument('--manifest',type=Path)
    p.add_argument('--dtype',choices=['fp32','bf16'],default='fp32')
    p.add_argument('--device',default='mps')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--chunk-seconds',type=float,default=30)
    p.add_argument('--max-new-tokens',type=int,default=512)
    p.add_argument('--language')
    a = p.parse_args(); torch.set_num_threads(2)
    model,processor = load(a.checkpoint,a.processor,
        dtype=torch.float32 if a.dtype=='fp32' else torch.bfloat16,device=a.device)
    capacity = round(a.chunk_seconds*16000)
    paths=json.loads(a.manifest.read_text()) if a.manifest else [a.audio]
    chunks=[]
    for path in paths:
        pcm,rate = sf.read(path,dtype='float32'); assert rate == 16000 and pcm.ndim == 1
        chunks.extend(pcm[i:i+capacity] for i in range(0,len(pcm),capacity))
    samples=sum(map(len,chunks))
    def recognize(batch):
        prepared = processor.apply_transcription_request(audio=batch,language=a.language,
            processor_kwargs=dict(return_tensors='pt',text_kwargs=dict(padding=True),
                audio_kwargs=dict(sampling_rate=16000,padding='longest',truncation=False))).to(a.device)
        prepared['input_features'] = prepared['input_features'].to(model.dtype)
        generated = model.generate(**prepared,max_new_tokens=a.max_new_tokens,do_sample=False)
        results = []
        for row in generated[:,prepared['input_ids'].shape[-1]:].tolist():
            stop = next((i for i,token in enumerate(row) if token in model.config.eos_token_id),None)
            assert stop is not None,'source reached generation cap'
            ids = row[:stop+1]
            results.append(dict(token_ids=ids,text=processor.decode(ids,return_format='transcription_only')))
        return results
    recognize(chunks[:a.batch])
    runs = []
    for index in range(a.runs):
        begin = time.perf_counter(); results = []
        for first in range(0,len(chunks),a.batch):
            results += recognize(chunks[first:first+a.batch])
            print('Run',index+1,'chunks',len(results),'/',len(chunks),flush=True)
        seconds = time.perf_counter()-begin
        row = dict(inference_seconds=seconds,rtfx=samples/16000/seconds,chunks=results,
            text=' '.join(result['text'] for result in results))
        runs.append(row); print(seconds,'seconds',row['rtfx'],'RTFx',flush=True)
    a.output.write_text(json.dumps(dict(repository=REPOSITORY,revision=REVISION,dtype=a.dtype,
        device=a.device,batch=a.batch,audio_seconds=samples/16000,chunk_seconds=a.chunk_seconds,
        timing_scope='Prepared model: CPU feature extraction, transfer, audio encoder, prefill and generation; file I/O and model loading excluded.',
        runs=runs),indent=2)+'\n')

if __name__ == '__main__': main()
