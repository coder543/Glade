"""Write an attributed fast/quality model card from saved native measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--fast-short',type=Path,required=True)
    p.add_argument('--fast-long',type=Path,required=True)
    p.add_argument('--quality-short',type=Path,required=True)
    p.add_argument('--quality-long',type=Path,required=True)
    p.add_argument('--fast-preparation',type=Path,help='First preparation report if it preceded the timing reports')
    p.add_argument('--quality-preparation',type=Path,help='First preparation report if it preceded the timing reports')
    p.add_argument('--license',type=Path,required=True)
    p.add_argument('--scores',type=Path,required=True)
    a=p.parse_args()
    metadata=json.loads((a.bundle/'fast/metadata.json').read_text())
    source,revision=metadata['repository'],metadata['revision']
    version=source.rsplit('-',1)[1].upper()
    rows=[]
    preparation_rows=[]
    scores=json.loads(a.scores.read_text())['results']
    quality_rows=[]
    for profile,paths in [('fast',[a.fast_short,a.fast_long]),('quality',[a.quality_short,a.quality_long])]:
        preparation=[]
        for path in paths:
            report=json.loads(path.read_text())
            assert report['repository']==source and report['revision']==revision
            elapsed=statistics.median(r['inference_seconds'] for r in report['runs'])
            seconds=report['runs'][0]['audio_seconds']
            duration='20 seconds' if abs(seconds-20)<0.01 else f'{int(seconds)//60} min {round(seconds)%60} s'
            rows.append(f'| {profile} | {duration} | {elapsed:.3f} s | {seconds/elapsed:.1f}× |')
            preparation.append(report['preparation_seconds'])
        first,cached=preparation
        prep_path=getattr(a,f'{profile}_preparation')
        if prep_path:
            prep_report=json.loads(prep_path.read_text())
            assert prep_report['repository']==source and prep_report['revision']==revision
            first=prep_report['preparation_seconds']
        first_label=f'{round(first)} s' if first<60 else f'{int(first)//60} min {round(first)%60} s'
        preparation_rows.append(f'| {profile} | {first_label} | {cached:.3f} s |')
        score=next(r for r in scores if r['result']==paths[-1].name)
        assert score['stable'] and len(score['scores'])==1
        normalized=score['scores'][0]['whisper']
        quality_rows.append(f"| {profile} | {normalized['errors']}/{normalized['reference_words']} | {normalized['wer']*100:.2f}% |")
    quality_metadata=json.loads((a.bundle/'quality/metadata.json').read_text())
    quality_policy=json.loads((a.bundle/'quality/runtime.json').read_text())
    quality_chunk_seconds=quality_policy['chunk_seconds']
    quality_chunk_count=len(json.loads(a.quality_long.read_text())['chunks'])
    decoder_id_note = ('''The batched graph returns `(partition, local)` in two FP16 channels;
reconstruct a token as `partition * 2048 + local`. Global IDs above 2,048 must
not be transported as a single FP16 value. The scalar FP32 decoder returns
a global token ID.''' if metadata['vocabulary_size'] > 2048 else
        'The decoder returns vocabulary token IDs and their predicted frame advances.')
    quality_frames=quality_metadata['frame_buckets']
    shape_description='/'.join(f'{s:,}' for s in quality_frames)
    padding_note=('The quality short-clip test pads to the bundle’s only static shape.'
        if len(quality_frames)==1 else 'Quality selects the smallest fitting static shape; its functions share learned weights.')
    card=f'''---
license: cc-by-4.0
base_model: {source}
pipeline_tag: automatic-speech-recognition
---

# Parakeet TDT 0.6B {version} — Core AI

Apple Core AI conversion of [NVIDIA Parakeet {version}](https://huggingface.co/{source}),
pinned to `{revision}`. Converted weights retain the upstream
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) license.
See LICENSE and NOTICE. This conversion is not endorsed by NVIDIA.

Choose one self-contained bundle:

- `fast/`: full finite Fourier relative attention, 192 encoder positions,
  fixed 15-second chunks, up to 128 independent chunks in the FP16 ANE decoder.
- `quality/`: full sinusoidal relative attention, {shape_description} encoder positions,
  exact tiled convolution subsampling, fixed {quality_chunk_seconds:g}-second chunks and an FP32 CPU
  decoder batching up to four independent chunks.

Both use W8A16 encoder weights, retaining selected sensitive projections in
FP16, and four concurrent encoder requests. Neither truncates attention within
its chunk or drops input audio. `runtime.json` records the qualified scheduling
policy. The two bundles trade speed for longer context; the labels describe the
measured JFK result rather than a universal quality ranking.

Requires physical Apple silicon on macOS 27 or iOS 27 and a model-specific host
runtime. Graphs accept model features and recurrent states, not audio files.
The host must implement the frontend, greedy TDT loop and tokenizer described
by metadata/sidecars. Weights and recurrent states are shared across static
functions; recurrent histories remain independent between utterances.
Vocabulary: {metadata['vocabulary_size']-1} nonblank tokens, blank ID
{metadata['blank_id']}, durations 0/1/2/3/4 and at most ten symbols per frame.
{decoder_id_note}
Retaining each emission frame and its predicted duration allows the host to
report native token and word timings at an 80 ms frame step. Word grouping
must join subwords and handle punctuation; these decoder alignments are not
a separate forced-alignment pass.

## Measured performance

M3 MacBook Air (16 GB), macOS 27 build 26A428. Medians after warmup;
frontend, encoder and decoding are included, while preparation, file I/O and
chunk planning are excluded. The audio is JFK's **“We choose to go to the Moon”**
speech: a **20-second excerpt** and the **18-minute 15-second recording**.
{padding_note}

| Bundle | Audio duration | Transcription | Audio / elapsed |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

Whisper-normalized WER against the supplied long-recording reference:

| Bundle | Word errors | WER |
| --- | ---: | ---: |
{chr(10).join(quality_rows)}

This is one English recording, not a general or multilingual accuracy evaluation.
Native quantization and FP16 decoder operation order can change token decisions.
The reported full-recording runs retain all audio, with 74 fast chunks or {quality_chunk_count}
quality chunks. These are distinct contexts and execution policies, not a
controlled kernel-only comparison.

## Device specialization and loading

Source `.aimodel` files specialize on the device. On the same Mac, preparation
of these published source assets took:

| Bundle | First observed preparation with specialization | Subsequent cached preparation |
| --- | ---: | ---: |
{chr(10).join(preparation_rows)}

Preparation includes model loading and compilation requested by Core AI, and
excludes warmup and transcription. These are observed cache histories, not
guaranteed fresh-install times: the underlying ANE cache state is not fully
observable, and OS/device/application changes can require specialization again.

The download contains portable source assets for on-device specialization.
`SHA256.json` lists distributed payload checksums.
'''
    (a.bundle/'README.md').write_text(card)
    shutil.copyfile(a.license,a.bundle/'LICENSE')
    notice=f'Core AI conversion of NVIDIA {source}\nUpstream revision: {revision}\nLicense: Creative Commons Attribution 4.0 International.\nhttps://creativecommons.org/licenses/by/4.0/\nChanges: channels-first Core AI graphs, W8A16 encoder quantization with selected FP16 projections,\nFourier/sinusoidal relative-position evaluation, exact tiled subsampling, batched decoder\nand removal of authoring source metadata. No NVIDIA endorsement is implied.\n'
    (a.bundle/'NOTICE').write_text(notice)
    for profile in ['fast','quality']:
        shutil.copyfile(a.license,a.bundle/profile/'LICENSE')
        (a.bundle/profile/'NOTICE').write_text(notice)
    for directory in [a.bundle/'fast',a.bundle/'quality',a.bundle]:
        entries=[]
        for f in sorted(directory.rglob('*')):
            if not f.is_file() or f==directory/'SHA256.json' or any(part.startswith('.') for part in f.relative_to(directory).parts):continue
            with f.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            entries.append(dict(path=str(f.relative_to(directory)),bytes=f.stat().st_size,sha256=digest))
        (directory/'SHA256.json').write_text(json.dumps(entries,indent=2)+'\n')
    print('Card and checksums:',a.bundle)

if __name__=='__main__':main()
