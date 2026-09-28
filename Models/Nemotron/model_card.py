"""Write a public model card and checksum inventory from packaged measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def elapsed(report):
    return statistics.median(r['processing_seconds'] for r in report['runs'] if not r['warmup'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--short', type=Path, required=True)
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--fluid-short', type=Path)
    p.add_argument('--fluid-full', type=Path, required=True)
    p.add_argument('--placement', type=Path, required=True)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--source-score-name', required=True)
    a = p.parse_args()
    metadata = read(a.bundle/'metadata.json')
    short, full, fluid, placement = map(read, [a.short, a.full, a.fluid_full, a.placement])
    multilingual = '3.5' in metadata['repository']
    license_name = 'openmdw-1.1' if multilingual else 'nvidia-open-model-license'
    license_url = 'https://openmdw.ai/license/1-1/' if multilingual else 'https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/'
    title = 'Nemotron 3.5 Multilingual' if multilingual else 'Nemotron English'
    languages = sorted(set(x.split('-')[0] for x in metadata.get('supported_locales', ['en'])))
    decoder_description = ('FP16 ANE-oriented recurrent predictor and vocabulary graphs' if metadata.get('decoder_backend') == 'ane'
        else 'FP32 CPU RNN-T decoder data')
    score_rows = {r['result']: r for r in read(a.scores)['results']}
    def wer(name):
        row = score_rows[name]
        assert row['stable'] and len(row['scores']) == 1
        score = row['scores'][0]['whisper']
        return f"{100*score['wer']:.2f}% ({score['errors']}/{score['reference_words']:,})"
    short_fluid = f'{elapsed(read(a.fluid_short)):.3f} s' if a.fluid_short else 'Not measured'
    context_note = ('The FluidAudio multilingual bundle declares 42 history positions; this conversion preserves the official Transformers configuration with 56 past positions. This is a runtime comparison with that context difference, not a controlled comparison of identical graphs.' if multilingual else 'Both runtimes use the 1.12-second streaming tier. FluidAudio is a black-box speed baseline; the official NVIDIA checkpoint in Transformers is the correctness oracle.')
    qualification = ('Short tests span seven languages with automatic and explicit prompts: 11 of 13 cases exactly match source token IDs. The other cases differ in German punctuation and a Chinese character. This is limited conversion testing, not broad multilingual WER validation. The upstream card distinguishes transcription-ready/broad-coverage languages from additional prompt slots intended for adaptation.' if multilingual else 'The short excerpt exactly matches official-source token IDs. Streaming state and token emission frames remain unchanged by output-buffer and cache-layout optimizations.')
    if multilingual:
        qualification += (' The projected encoder output exceeded a 5% numerical-error gate, reaching about 17% relative RMS on a diagnostic fixture. An independent FP32 calculation using the same dequantized W8 weights reproduced the amplification; native error against that quantized reference was 0.18–1.99%. Transcript comparisons against the original unquantized source are therefore reported separately from numerical conversion checks.')
    assert placement['stage_intervals'] > 0
    assert placement['stage_intervals'] == placement['stages_with_one_ane_prediction'] == placement['unique_ane_predictions']
    assert placement['gpu_intervals_for_target'] == 0
    card = f'''---
license: other
license_name: {license_name}
license_link: {license_url}
base_model: {metadata['repository']}
pipeline_tag: automatic-speech-recognition
language: {json.dumps(languages)}
tags: [core-ai, apple-neural-engine, streaming, quantized]
---

# {title} — Core AI

Public Apple Core AI assets derived from [{metadata['repository']}](https://huggingface.co/{metadata['repository']}/tree/{metadata['revision']}), revision `{metadata['revision']}`.
Targets physical Apple silicon devices running macOS 27 or iOS 27. These are source `.aimodel` assets that specialize on the device, not Core ML models or precompiled device-specific binaries.

The bundle contains an ANE-oriented W8A16 streaming encoder, FP16 causal subsampling, {decoder_description}, vocabulary and frontend coefficients. Each update consumes **1.12 seconds** of new 16 kHz mono audio. Attention, convolution, subsampling and recurrent decoder state persist across updates. The selected encoder has one input shape; the smaller subsampling asset shares weights between initial and subsequent entry points. Runtime geometry and language prompts are in `metadata.json`.

These are model assets, not a standalone application. A host must implement continuous feature extraction, preserve the graph states, and run greedy recurrent decoding using the provided data. Token emission frames are not qualified word-boundary alignments.

## Measured performance

M3 MacBook Air, 16 GB, macOS 27, Release host runtime. JFK's **“We choose to go to the Moon”** speech: a 20-second excerpt and the full **18 minutes 15 seconds** (1,095.3 s). Medians of three runs after one warmup; preloaded PCM, no realtime pauses. Includes feature extraction, all graph calls, recurrent decoding, partial transcript retrieval and final flush. Excludes loading and file I/O. Higher RTFx is faster.

| Runtime | 20s excerpt | Full speech | Full RTFx |
| --- | ---: | ---: | ---: |
| This Core AI bundle | {elapsed(short):.3f} s | {elapsed(full):.3f} s | {full['audio_seconds']/elapsed(full):.1f}× |
| FluidAudio 1.12s | {short_fluid} | {elapsed(fluid):.3f} s | {fluid['audio_seconds']/elapsed(fluid):.1f}× |

Observed complete preparation: **{short['load_seconds']:.2f} s**, followed by **{full['load_seconds']:.3f} s** cached preparation in a new process. These include loading and any requested specialization, before warmup. Opaque driver caches may reuse related work; these are not guaranteed pristine-install compilation times.

A separate warmed short trace captured **{placement['unique_ane_predictions']} ANE predictions across {placement['stage_intervals']} graph calls**, with zero target-process GPU intervals. This establishes ANE participation in those calls, not arithmetic-unit occupancy or the absence of CPU work. iPhone performance and placement are not yet qualified. No energy-use claim is made.

{context_note}

## Accuracy and source

Official source: Transformers 5.16.0 FP32 CPU/SDPA streaming generation from the pinned NVIDIA weights. Full-speech Whisper-normalized WER is **{wer(a.full.name)}** for this bundle and **{wer(a.source_score_name)}** for the official FP32 source. Reference text: [stt-bench-matrix](https://github.com/coder543/stt-bench-matrix/blob/4689df1aec5dd0e96b223caf3a9a176675c10fa5/samples/jfk_rice_16k.txt). One recording does not establish a general accuracy ranking.

{qualification}

FluidAudio library revision: `5c51c5c93afff0d89594a2a93c3103e790ba648c`. Converted baseline model revision: `{'1a41b75758b0337ff67db7d5408280aaaf23074e' if multilingual else 'e673531caa6d25ab7baf5a8c14c9b99ba1551838'}`. Its source checkpoint identity was not independently verified.

## License

Distributed under [{license_name}]({license_url}); see `LICENSE` and `NOTICE`. `SHA256.json` records the size and SHA-256 of every distributed file other than the inventory itself.
'''
    (a.bundle/'README.md').write_text(card)
    inventory = []
    for file in sorted(a.bundle.rglob('*')):
        if not file.is_file() or file.name == 'SHA256.json':
            continue
        with file.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        inventory.append(dict(path=str(file.relative_to(a.bundle)), bytes=file.stat().st_size, sha256=digest))
    (a.bundle/'SHA256.json').write_text(json.dumps(inventory, indent=2)+'\n')


if __name__ == '__main__':
    main()
