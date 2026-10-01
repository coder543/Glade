"""FP32 checkpoint oracle on the native run's exact cuts, plus token/WER checks."""
import argparse,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from Parakeet110M.reference import load,features,vocabulary,encode,tdt,ctc


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--tdt',type=Path,required=True);p.add_argument('--ctc',type=Path,required=True)
    p.add_argument('--truth',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    native={mode:json.loads(getattr(a,mode).read_text()) for mode in ['tdt','ctc']}
    chunks=native['tdt']['chunks'];assert chunks==native['ctc']['chunks']
    pcm,sr=sf.read(a.audio,dtype='float32');assert sr==16000 and pcm.ndim==1
    model,state=load(a.checkpoint);sp=vocabulary(a.checkpoint);sources={mode:[] for mode in native}
    end=0;start=time.perf_counter()
    for index,chunk in enumerate(chunks):
        assert chunk['start_sample']==end
        audio=pcm[end:end+chunk['sample_count']];end+=len(audio)
        mel,valid=features(audio,state);hidden=encode(model,mel,valid)
        for mode,decode in [('tdt',tdt),('ctc',ctc)]:
            ids,starts,ends=decode(model,hidden)
            sources[mode].append(dict(**chunk,text=sp.decode(ids),token_ids=ids,starts=starts,ends=ends))
        print(f"Source {index+1}/{len(chunks)}",flush=True)
    assert end==len(pcm)
    normalize=EnglishTextNormalizer({});truth=normalize(a.truth.read_text()).split()
    def score(text):
        errors=Levenshtein.distance(truth,normalize(text).split())
        return dict(errors=errors,reference_words=len(truth),wer=errors/len(truth))
    comparisons={}
    for mode in native:
        for run in native[mode]['runs']:
            assert len(run['token_ids'])==len(chunks)
            assert run['token_ids']==native[mode]['runs'][0]['token_ids']
            for field in ['word_timings','token_timings']:
                assert len(run[field])==len(chunks)
                for chunk,times in zip(chunks,run[field]):
                    last=-1
                    for t in times:
                        b,e=t['startSeconds'],t['endSeconds']
                        assert math.isfinite(b) and math.isfinite(e) and 0<=b<=e<=chunk['sample_count']/16000+1e-6 and b>=last
                        last=b
            assert [len(t) for t in run['token_timings']]==[len(t) for t in run['token_ids']]
        actual=native[mode]['runs'][0];text=' '.join(c['text'] for c in sources[mode])
        comparisons[mode]=dict(source_text=text,source_score=score(text),native_score=score(actual['text']),
            different_token_chunks=[i for i,(n,s) in enumerate(zip(actual['token_ids'],sources[mode])) if n!=s['token_ids']],
            normalized_word_edits=Levenshtein.distance(normalize(text).split(),normalize(actual['text']).split()))
    report=dict(reference='Independent Transformers FP32 modules strictly mapped from the original NeMo checkpoint; original CTC head; deterministic frontend; exact native chunk cuts.',
        reference_seconds=time.perf_counter()-start,audio_seconds=len(pcm)/16000,comparisons=comparisons,chunks=sources,
        timing_validation='Finite ordered native boundaries within chunks; not human-annotated boundary accuracy.')
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(comparisons,indent=2),flush=True)

if __name__=='__main__':main()
