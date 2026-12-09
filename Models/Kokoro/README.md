# Kokoro-82M for Glade

Published bundle: [coder543/kokoro-82m-glade](https://huggingface.co/coder543/kokoro-82m-glade).

A specialized Swift **text → Misaki → 24 kHz mono PCM** runtime for
[hexgrad/Kokoro-82M v1.0](https://huggingface.co/hexgrad/Kokoro-82M).
The native Swift runtime is Mac-qualified; iPhone qualification is not included.

Kokoro is non-autoregressive: ALBERT encodes phonemes, bidirectional LSTMs predict
integer durations, duration expansion creates acoustic positions, and convolutional
prosody/acoustic networks feed an iSTFTNet waveform generator. It has no generated
text-token loop. It is predominantly convolutional, but LSTMs, utterance-wide
instance normalization, periodic Snake activations and Fourier synthesis require
more care than a plain CTC encoder.

The qualified layout uses public Apple APIs:

| Stage | Implementation |
| --- | --- |
| Text ALBERT and CNN | Core AI, ANE preferred |
| Duration/text/shared bidirectional LSTMs | CPU Accelerate, FP32; input projections batched across positions |
| F0/noise prediction and acoustic decoder | Core AI; ANE for compact profiles, GPU for native context |
| Harmonic source and 20-point STFT | Native CPU |
| Convolutional waveform generator | Core AI, explicitly GPU preferred |
| 20-point inverse STFT / overlap-add | Native CPU |

The generator's fully FP16 ANE experiments either produced large numerical
errors or aborted inside Apple's runtime after successful preparation. The
qualified generator uses FP16 kernels/inputs and FP32 normalization statistics
on GPU. An ANE preference on that FP32-statistics graph produced correct output
at essentially the GPU control's latency; preference alone establishes no
placement. **This is not a qualified all-ANE vocoder.** See the
[measurements and rejected experiments](../../Benchmarks/Kokoro/README.md).

## Semantics

- Original weights, vocabulary, length-dependent voice tables and 24 kHz output.
- Durations retain ties-to-even rounding and the original minimum of one frame.
- Global normalization excludes padding. Every convolution masks extra positions
  before the next kernel. Independent waveform chunks are not substituted.
- Large-stride transposed convolution uses an exactly equivalent polyphase
  convolution. FP32 authoring comparisons against the original model pass below
  `4e-6` relative RMS.
- Four-dimensional conditioning projections preserve channel broadcast axes.
  A linear/chunk/unsqueeze expression produced an incorrect temporal bias in
  Core AI when channel and temporal dimensions were both 512.
- The seeded native Gaussian source preserves the source distribution; it does
  not promise PyTorch's exact RNG sequence. A matched Gaussian fixture is
  available for numerical qualification.

The native-context experiment has **512 token slots** including two boundary
tokens and **1,280 acoustic frames** (32 seconds of generated audio). It retains
upstream's up-to-510-phoneme chunks, including full-utterance normalization.
Text executes on ANE; prosody, acoustic decoding and the vocoder use GPU.
The M3 ANE compiler rejects the larger prosody/acoustic graphs, and attempted
exact reduction rewrites did not produce a qualified ANE replacement.
The compact long-form control uses 96 token slots and 192 acoustic frames, with
ANE prosody/acoustic decoding. Both profiles retain the same learned weights
and `af_heart` / `am_adam` voice tables; measured voice qualification uses
`af_heart`. See [native-context results](../../Benchmarks/Kokoro/NativeContext.md).
Over-capacity input throws; it is not silently truncated or split.

## Swift

```swift
let bundle = try KokoroModelBundle(directory: modelDirectory)
let kokoro = try KokoroSynthesizer(bundle: bundle)
try await kokoro.prepare()
let speech = try await kokoro.synthesize(TTSRequest(.text("A gentle breeze moves through the trees."), voice: "af_heart"))
// speech.pcm: Float samples at speech.sampleRate == 24_000
try await kokoro.unload()
```

`.automatic` follows the bundle's validated per-stage compute preferences.
`.gpu` and `.cpu` are explicit control policies. The current library does not
force an unqualified all-ANE generator.

The common `TTSSynthesizing` and `TTSSynthesisSession` APIs accept ordinary text
with all eight Kokoro languages, separate American/British English profiles and
all 54 trained voices. English ports Misaki's context processing and trained
spaCy/BART components; Japanese uses BSD MeCab/UniDic and Cutlet; Mandarin uses
native normalization, Jieba and pinyin transcription. Other languages and British
out-of-dictionary words use permissive pronunciation data and Charsiu inference.
The frontend data is included in the bundle, without an additional download.
Resolved English pronunciations survive punctuation-based chunk planning.
The low-level phoneme API remains available for controls. Original Apache-licensed
neural/planning reference code is loaded without importing GPL phonemizers.

The full native-context Moon pass preserves all 41 upstream chunks (up to
509 phonemes), generating 12 min 13 s in 34.44 seconds (21.3×). The compact
64-symbol benchmark covers the same phonemes but changes utterance boundaries
and therefore does not establish equivalent prosody. Native context is the
recommended long-form experiment. Its download is 189.7 MB, only about 106 KB
larger than the compact control, while accounted runtime memory rises to 1.31 GiB.

## Export and run

Authoring dependencies tested: Python 3.11, PyTorch 2.9.0, transformers 5.12.1,
coreai-torch 0.4.2, kokoro 0.9.4, misaki 0.9.4, and spaCy's `en_core_web_sm` 3.8.
The source checkpoint directory supplies `config.json`, `kokoro-v1_0.pth`,
`README.md` and `voices/{af_heart,am_adam}.pt`. Resolve/download one upstream
snapshot, then verify its files against the Hub's recorded hashes.

```sh
python Models/Kokoro/export.py --checkpoint /path/to/upstream \
  --output /path/to/bundle --misaki /path/to/frontend --tokens 512 --frames 1280 --frontend-device gpu
swift build -c release --product kokoro-coreai-bench
.build/release/kokoro-coreai-bench --model /path/to/bundle \
  --phonemes 'həlˈO.' --output /path/to/result.json --runs 5
```

The CLI writes a WAV alongside its report. Timed synthesis includes packing,
CPU recurrence, all neural stages, harmonic synthesis and inverse STFT. G2P,
preparation and WAV file writing are separate. `--clear-caches` invalidates only
this bundle's entries through the public Core AI cache API. This does not prove
that every underlying driver/compiler cache is cold.

Export defaults select the native-context profile. For the compact control,
pass `--tokens 96 --frames 192 --frontend-device ane`. An optional
`--phonemes-file` supplies an exact longer reference fixture without re-running
G2P. Long-form benchmarks select the supplied original plan with
`--chunks PLAN --chunk-set native_chunks`; they report a capacity error rather
than silently making additional cuts.

`--fixture` uses the source Gaussian samples and durations for comparisons;
normal performance reports do not use that override. Graph fixtures and audio
are research artifacts, not required distribution files. Retained assets and
measurements live in private scratch storage, outside Git.

Weights and upstream Kokoro code use Apache-2.0; see [UPSTREAM-LICENSE](UPSTREAM-LICENSE).
Kokoro acknowledges StyleTTS2/iSTFTNet in its upstream documentation.
