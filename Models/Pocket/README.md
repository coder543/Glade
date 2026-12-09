# Pocket TTS

Published bundle: [coder543/pocket-tts-glade](https://huggingface.co/coder543/pocket-tts-glade).

The [October 20 publication](https://huggingface.co/coder543/pocket-tts-glade/commit/fb6cbbd6a21c6de27e9a63d82a69bbbdd7b4599a)
contains the coherent schema-3 seven-language bundle and all six small English
variants under `small/18m`, `small/18m-refl`, `small/7m`, `small/7m-refl`,
`small/2m` and `small/2m-refl`. All 384 payload/card files were verified against
the Hub's native checksums. The repository remains in the Glade TTS collection.
The current packages have Mac qualification; earlier phone measurements describe
the previous 512-position packages. Current phone qualification is separate.

Swift/Core AI implementation of Kyutai's Pocket TTS checkpoints, including the
October 2026 small English models and the original language profiles for
English, French, German, Portuguese, Italian, Spanish and Dutch.
Languages are independent downloads. English includes **Alba** and **Anna**;
the other profiles include **Estelle**, **Juergen**, **Rafael**, **Giovanni**,
**Lola** and **Daan**, respectively. These are Kyutai's official precomputed
conditioning states, matched to each language's weights.
Each language also includes Reader A, Reader B, Kokoro Heart and Kokoro Adam,
encoded from CC BY 4.0 LibriSpeech recordings and newly generated Kokoro
examples with that checkpoint.

Each profile retains its original tokenizer, character replacements, sentence
planning and sampling conventions. Pocket works on text tokens and does not use
Misaki. Neural language weights, codec parameters and latent normalization differ
between languages and are kept separate. Root `metadata.json` declares the
profile inventory; `languages.json` declares exact optional download groups.
The four sample voices add approximately 13 MB per language.

Native text processing is checked against 70 original-source cases across all
seven languages. FP32 export controls check every language/codec graph before
quantization. Runtime qualification is recorded in
[the benchmark report](../../Benchmarks/Pocket/README.md).

## Architecture and conventions

This is an autoregressive speech generator, rather than an encoder-heavy model:

1. A Unigram tokenizer and embedding table condition a causal Transformer.
2. Every autoregressive step generates one 32-dimensional audio latent,
   representing 80 ms of audio. The flow head uses the checkpoint's one-step
   LSD, drifting or pointwise sampler, with temperature 0.3.
3. Mimi expands the latents through its causal Transformer and convolutional
   waveform decoder into mono 24 kHz PCM.

| English profile | Language layers × width | Query / KV heads | Audio decoder | Sampler / EOS |
| --- | --- | --- | --- | --- |
| Original | 6 × 1,024 | 16 / 16 | 2 × 512 | LSD / −4 |
| 18.2M | 8 × 512 | 8 / 8 | 12 × 128 | drifting / −1 |
| 6.9M | 8 × 224 | 8 / 2 | 12 × 128 | drifting / −1 |
| 1.9M | 8 × 112 | 3 / 1 | 4 × 128 | pointwise / −1 |

Each small profile also has an upstream reward-finetuned (`_refl`) checkpoint.
The advertised small-model counts include generation and waveform decoding;
the separate reference-audio encoder adds storage when voice cloning is included.
Both official preset KV states and audio-reference conditioning are supported.
The native prompt encoder preserves the source's 20 ms fade, 80 ms final pause,
causal attention and convolution histories, speaker projection, and optional
BOS before the voice prefix.

Source sentence splitting, the 50-token chunk target, EOS threshold, extra
frames after EOS, full language history, and 5 ms per-chunk fade-in are retained.
Oversized unsplittable source chunks are retained; an utterance that cannot fit
the configured full-history cache reports an error instead of truncating text
or dropping history. The complete Moon reference uses the same 90 chunks and
prepared token IDs as Kyutai's source.

New exports use a 1,024-position language cache, including the selected voice's
prefix. Mimi keeps its native 250-position attention context for original models
or 50 positions for the small models, at 200 positions/second, along with the
convolution histories and overlap-add tails.
This audio-decoder window is part of the released model.

## Specialized implementation

- Language projections use four-dimensional pointwise convolutions. Each full
  decode plus flow head executes as one graph. Grouped-query models keep only
  their actual KV heads in the cache.
- The exporter supports FP16 or INT8 language weights with FP16 activations.
  Mimi weights stay FP16. Source timestep embeddings for the one-step sampler
  are folded as constants.
- FP16 normalization statistics and ELU eliminate costly device transitions.
  Numerical differences are measured against the original FP32 implementation.
- Transposed convolutions are expressed as exact phase projections and
  overlap-add. This avoids an unsupported stride-16 interleave and the numerical
  errors observed with the original transposed-convolution lowering.
- The shared codec asset exposes batches of 1, 2, 4 and 8 consecutive latents.
  Histories advance in order; the last partial batch uses smaller entrypoints.
  This preserves every sample and does not make independent audio windows.
- Host caches append only new language KV positions. Codec shifts use bulk
  copies, without retaining a second state snapshot. Fixed full-context codec
  masks are reused.

Each profile contains language, waveform decoder and voice encoder `.aimodel`
packages, its tokenizer, embedding/projection resources, preset caches, schema-3
metadata and licenses. The voice encoder loads only for reference conditioning.
Fixture inputs and reference outputs are retained separately from published
downloads. Hardware placement is verified separately with Instruments.

```swift
let bundle = try PocketModelBundle(directory: modelDirectory)
let synthesizer = try PocketSynthesizer(bundle: bundle, language: .english, voice: "anna") // codec batch 8
try await synthesizer.prepare()
let audio = try await synthesizer.synthesize(text: text, seed: 42) { pcm in
    // Ordered 24 kHz mono audio buffers.
}
try await synthesizer.unload()
```

Choose `codecBatchSize: 1` for the smallest output buffers. The default of eight
amortizes codec work while producing 640 ms audio buffers. The result currently collects all
PCM, even when the callback is supplied. Sampling uses the same Gaussian
distribution as the source, but a different deterministic PRNG sequence;
seed equality across the two runtimes does not imply waveform equality.

To condition the model with an audio file, pass
`referenceVoice: try TTSVoiceReference(audioURL: url)` instead of a preset in the
initializer. `prepare()` encodes the reference once; `setReferenceVoice(_:)`
changes or clears it. References are limited to 30 seconds. `unload()` releases
the executable models and retains only the bounded encoded voice prefix for
reuse. Changing language invalidates that prefix. A named voice on an individual
request overrides reference conditioning for that request.

## Export

Use locally resolved upstream snapshots and the Core AI Python authoring tools:

```sh
python Models/Pocket/export.py \
  --checkpoint /path/to/checkpoint --source /path/to/kyutai-source \
  --tokenizer /path/to/tokenizer.json --voice /path/to/alba.safetensors \
  --extra-voices /path/to/anna.safetensors --language english \
  --output /path/to/english-export
```

`Models/Pocket/package-languages.py --exports DIR --output DIR` packages all
seven completed exports, strips authoring paths without altering graphs, and
writes the profile and download manifests.

`export_sample_voices.py --checkpoint DIR --source DIR --tokenizers DIR --output BUNDLE`
uses the original audio-prompt frontend to add the four sample voices to each
language or a standalone small-model bundle, then updates manifests when present.
Neural inference graphs are unchanged.

Defaults select W8A16 language weights, FP16 codec/normalization/ELU, a
1,024-position language cache, 32-position prefill and codec batches 1/2/4/8.
`--precision fp16`, `--normalization fp32`, `--codec-activation-precision fp32`,
`--gpu-language` and `--attention-layout headwise` retain experimental controls.
Use `--stage language|codec|voice_encoder|resources` only with the exact same
export configuration; the exporter rejects mixed staged bundles. Select small
profiles with `--language english_18m_2026-10`, `english_7m_2026-10`,
`english_2m_2026-10`, or their `_refl` counterparts.

Use `pocket-coreai-bench --model BUNDLE --verify-graphs --reference-dir EXPORT
--output REPORT` to check the packaged graphs against the separate FP32 fixtures.
The text benchmark records each measured pass's waveform, elapsed time, audio
duration, and sampled memory peak; WAV writing is outside the measured interval.

## Provenance and licensing

- [Weights](https://huggingface.co/kyutai/pocket-tts):
  `a72dba0d1a5f1387c104f9d3e17abb8ab60b4fae`,
  per-language `model.safetensors`; **CC-BY-4.0**.
- [Kyutai source](https://github.com/kyutai-labs/pocket-tts):
  `da629e60b68fc141a790daa05630735966b68720`; **MIT**.
- Tokenizers and official preset conditioning use the same model repository
  snapshot and per-variant directory. States are never reused across checkpoints.

The bundle includes the weight license as `LICENSE`, code license as
`CODE-LICENSE`, and attribution in its metadata. Conversion and quantization
change inference representation, not authorship or ownership of the model.
