# Paradee-8M for Glade

Native Swift text-to-24-kHz-PCM synthesis for
[Paradee v1.1](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.1) and
[v1.0](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.0).
Both support American English and one learned voice, Kokoro's `af_heart`.
Ordinary text uses the bundled Misaki frontend; callers can also supply phonemes.
The [published repository](https://huggingface.co/coder543/paradee-8m-glade)
contains V1.1 at its root and V1.0 under `v1.0/`.

Both distributions provide the full upstream 512-position text model: 510
phonemes plus two boundary tokens. The standard text API follows the author's
sentence-first splitting policy, phonemizes each sentence in context, and splits
oversized sentences at the last phoneme-space within the limit. Duration overflow
retries smaller units before delivering PCM, preserving the full source text.
There is no short-chunk profile in the app catalog.

## Runtime design

The releases share text ALBERT/CNN, pitch/noise prediction, acoustic decoding,
192-wide bidirectional CPU LSTMs, and duration rounding. Four Core AI assets and
FP16 CPU weight storage supply the learned parameters. Schema 2 metadata selects
the actual waveform architecture rather than inferring it from missing files.

| Release | Learned parameters | Waveform path | Full package |
| --- | ---: | --- | ---: |
| 1.1 | 7,884,450 | Frame-rate source-filter head and native DSP | 22.2 MB |
| 1.0 | 8,080,406 | Upsampling generator, native ISTFT and phase filter | 23.0 MB |

Both packages include the 11.0 MB American English Misaki frontend and use 2,048
acoustic frames. Counts precede weight-normalization materialization and exclude
fixed tables and frontend parameters. V1.1 contains 4,231,828 text-side and
3,652,622 decoder-side parameters, including its 990,018-parameter waveform head.

The full-context profile requests ANE for text and GPU for prosody/acoustic.
On this M3, the large prosody/acoustic assets failed ANE specialization; explicit
GPU preferences avoid repeating failed attempts. V1.1 also uses ANE for its head.
V1.0 uses a GPU FP16 vocoder with FP32 normalization; its other graphs use INT8
weights and FP16 activations. V1.1's four graphs use INT8 weights/FP16 activations.
Hardware interval measurements demonstrate execution placement, not ALU utilization.

V1.1's head predicts harmonic gains, phase adjustments, noise gains and pulse
shifts at 80 frames per second. Native Swift reconstructs the original
64-harmonic source, pitch-modulated noise and short-window burst path. Centered,
reflect-padded STFT grids retain the 600-point/150-sample and
150-point/75-sample transforms. Phase accumulates in FP64 before FP32 interpolation.
All 26,654 exact FP32 window/warp values ship in `signal.json` and `signal.f32`.
V1.0 retains its original 20-point/5-sample waveform ISTFT and 33-frame phase filter.

Padding is excluded from utterance normalization and masked between convolutions.
Only valid outputs enter native reconstruction. The low-level phoneme API reports
capacity errors; ordinary text planning preserves the entire input.

## Swift and CLI

```swift
let bundle = try ParadeeModelBundle(directory: modelDirectory)
let runtime = try ParadeeSynthesizer(bundle: bundle)
try await runtime.prepare()
let result = try await runtime.synthesize(
  TTSRequest(.text("A gentle breeze moves through the trees.")))
// result.pcm contains 24 kHz mono Float samples.
try await runtime.unload()
```

```sh
python Models/Paradee/export.py --version 1.1 --checkpoint /path/to/upstream \
  --source /path/to/author-repo --output /path/to/new-bundle \
  --misaki /path/to/frontend --tokens 512 --frames 2048 \
  --precision w8a16 --cpu-fp16-storage \
  --text-device ane --prosody-device gpu --acoustic-device gpu --head-device ane
swift build --package-path GladeCLI -c release --product glade --jobs 4
glade tts --model /path/to/new-bundle \
  --text 'A gentle breeze moves through the trees.' --output breeze.wav
```

For v1.0, select `--version 1.0`, its pinned checkpoint/source below, and
`--vocoder-device gpu --vocoder-precision fp16`. Each export requires a fresh
directory and writes all four stages. Per-stage device flags accept `ane`, `gpu`
or `cpu`. Export checks padded FP32 stages against the original implementation,
captures explicit noise fixtures, and records parameter/buffer inventories.
`Models/Distribution/package_tts.py` strips debug metadata while checking unchanged
graph signatures and operation statistics. Ordinary-text benchmarks use
`glade benchmark tts` so Misaki remains inside the measured pipeline.

| Release | Checkpoint revision | Source revision |
| --- | --- | --- |
| 1.1 | `330617ad1f097b4f6b02c103e54b39006c090b45` | `606e16e12f53bc6dfb814fe89fef338726687161` |
| 1.0 | `f662642d44c03c17588e4176469c54d462c0b623` | `9c8b4d7504cbee7e64de2d0341bb690f0b0ab708` |

Original model/source licenses are Apache-2.0. See the
[current qualification report](../../Benchmarks/Paradee/v1.1.md) for full-pipeline
measurements and placement. Earlier 96-token/192-frame experiments are research
controls, with less context than upstream; they are not the published profiles.
[Historical v1.0 measurements](../../Benchmarks/Paradee/README.md) remain separate.
