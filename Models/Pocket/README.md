# Pocket TTS

Published bundle: [coder543/pocket-tts-glade](https://huggingface.co/coder543/pocket-tts-glade).

Specialized Swift/Core AI implementation of Kyutai's default six-layer Pocket
checkpoints for English, French, German, Portuguese, Italian, Spanish and Dutch.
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

1. A Unigram tokenizer and embedding table condition six causal Transformer
   layers, width 1,024, with 16 attention heads.
2. Every autoregressive step generates one 32-dimensional audio latent,
   representing 80 ms of audio. A six-block flow head evaluates the released
   one-step LSD sampler, with temperature 0.3.
3. Mimi expands the latents through two causal Transformer layers and a
   convolutional waveform decoder into mono 24 kHz PCM.

The exact checkpoint has 109.5 million parameters, including Mimi's unused
voice-audio encoder. The shipped graphs omit that encoder and load matching
precomputed conditioning caches for the official presets and reference samples.

Source sentence splitting, the 50-token chunk target, EOS threshold, extra
frames after EOS, full language history, and 5 ms per-chunk fade-in are retained.
Oversized unsplittable source chunks are retained; an utterance that cannot fit
the configured full-history cache reports an error instead of truncating text
or dropping history. The complete Moon reference uses the same 90 chunks and
prepared token IDs as Kyutai's source.

The language cache holds 512 positions, including the selected voice's prefix (126 positions for Alba, 159 for Anna).
Mimi keeps its native 250-position attention context at 200 positions/second
(1.25 seconds), along with the convolution histories and overlap-add tails.
This audio-decoder window is part of the released model.

## Specialized implementation

- Language projections use four-dimensional pointwise convolutions. Each full
  six-layer decode plus flow head executes as one graph.
- INT8 language weights retain FP16 activations. Mimi weights stay FP16.
  Source timestep embeddings for the one-step sampler are folded as constants.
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
  masks and rotary frequencies are reused.

Each profile contains two `.aimodel` packages, its tokenizer,
embedding/projection resources, preset caches, metadata and licenses. Both assets
prefer ANE. Fixture inputs and reference outputs are retained separately from
published downloads. Hardware placement is verified separately with Instruments.

```swift
let bundle = try PocketModelBundle(directory: modelDirectory)
let synthesizer = try PocketSynthesizer(bundle: bundle, language: "en", voice: "anna") // codec batch 8
try await synthesizer.prepare()
let audio = try await synthesizer.synthesize(text: text, seed: 42) { pcm in
    // Ordered 24 kHz mono audio buffers.
}
try await synthesizer.unload()
```

Choose `codecBatchSize: 1` for the smallest output buffers. The default of eight
amortizes codec work while producing 640 ms audio buffers after only a few tens
of milliseconds of generation on this Mac. The result currently collects all
PCM, even when the callback is supplied. Sampling uses the same Gaussian
distribution as the source, but a different deterministic PRNG sequence;
seed equality across the two runtimes does not imply waveform equality.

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
language, then updates both manifests. Neural inference graphs are unchanged.

Defaults select W8A16 language weights, FP16 codec/normalization/ELU, a
512-position language cache, 32-position prefill and codec batches 1/2/4/8.
`--precision fp16`, `--normalization fp32`, `--codec-activation-precision fp32`,
`--gpu-language` and `--attention-layout headwise` retain experimental controls.
The headwise ANE alternative aborted at inference and is not qualified.
Use `--stage language|codec|resources` only with matching bundle configuration.

## Provenance and licensing

- [Weights](https://huggingface.co/kyutai/pocket-tts):
  `3e82814a68665eec246ff649b14c71331f955c06`,
  per-language `model.safetensors`; **CC-BY-4.0**.
- [Kyutai source](https://github.com/kyutai-labs/pocket-tts):
  `41cbc84af539ea78a804ffca5f9c6edc1a22ce44`; **MIT**.
- Tokenizer from `kyutai/pocket-tts-without-voice-cloning`:
  `1e08e6a23401048648a9fdcfde2f89348215c2a7`.
- Official preset conditioning from that repository:
  `1e08e6a23401048648a9fdcfde2f89348215c2a7`.

The bundle includes the weight license as `LICENSE`, code license as
`CODE-LICENSE`, and attribution in its metadata. Conversion and quantization
change inference representation, not authorship or ownership of the model.
