"""Explicit source/native Ultra checks on a public multilingual audio manifest.

This is a conversion qualification sample, not an accuracy leaderboard. Source
and native inference run sequentially; audio and detailed transcripts stay out
of the repository.
"""
import argparse,json,subprocess
from pathlib import Path
import soundfile as sf
import torch
from reference import load,features,encode,decode,vocabulary,identity


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','bundle','benchmark','manifest','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(2)
    model,state=load(a.checkpoint); tokenizer=vocabulary(a.checkpoint)
    assert identity(model)[0]=='moondream/parakeet-ultra'
    files=json.loads(a.manifest.read_text()); records=[]
    for index,file in enumerate(files):
        pcm,rate=sf.read(file,dtype='float32'); assert rate==16000 and pcm.ndim==1 and len(pcm)<=30*rate
        mel,valid=features(pcm,state)
        ids=decode(model,encode(model,mel,valid))
        # decode's ordinary return contains the tokens and their frame indices.
        source_ids=ids[0]
        output=a.output.with_name(a.output.stem+f'-native-{index}.json')
        subprocess.run([str(a.benchmark.resolve()),'--model',str(a.bundle),'--audio',str(file),
            '--output',str(output),'--chunk-seconds','30','--decoder','ane','--batch','128',
            '--encoder-concurrency','4','--decoder-reuse-outputs','--decoder-cache-features',
            '--allow-decoder-rounding','--runs','1'],check=True)
        native=json.loads(output.read_text())['runs'][0]
        timings=native['word_timings'][0]
        for word in timings:
            assert 0<=word['startSeconds']<=word['endSeconds']<=len(pcm)/rate,word
        record=dict(audio=str(file),source_text=tokenizer.decode(source_ids),native_text=native['text'],
            token_parity=source_ids==native['token_ids'][0],source_ids=source_ids,native_ids=native['token_ids'][0],
            native_seconds=native['inference_seconds'],word_timings_checked=len(timings))
        records.append(record); print(record,flush=True)
    a.output.write_text(json.dumps(dict(repository=identity(model)[0],revision=identity(model)[1],
        cases=records,note='Small public multilingual conversion sample, not a general WER benchmark.'),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
