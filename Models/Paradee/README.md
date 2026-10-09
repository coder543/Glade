# Paradee-8M for Glade

Published bundle: [coder543/paradee-8m-glade](https://huggingface.co/coder543/paradee-8m-glade).

Specialized Swift text/phonemes-to-24-kHz-PCM synthesis for
[sahilmahendrakar/Paradee-8M-v1.0](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.0).
English, one learned voice (`af_heart`). The native Swift runtime is Mac-qualified; iPhone qualification is not claimed.

The released text student has 4.23M parameters; its decoder has 3.85M. The
ALBERT/CNN/recurrent architecture is inherited from Kokoro with smaller widths,
a learned constant style, and a projection to the original 512-channel acoustic
feature space. Its waveform generator also has smaller channels. The released
33-frame phase-locking filter is part of the model and remains enabled.

## Runtime design

- Text ALBERT/CNN, pitch/noise prediction and acoustic decoding use Core AI with
  ANE preference. A bounded Instruments trace verifies ANE predictions in every
  one of twenty calls to each stage, with zero GPU intervals in those scopes.
- The 192-wide bidirectional LSTMs and duration rounding run through CPU
  Accelerate. Input projections are batched across all positions. CPU weight
  storage is FP16 in the compact bundle, expanded once to FP32 for computation.
- Waveform generation uses Core AI on GPU, with FP16 convolution weights and
  FP32 normalization statistics. Its fully FP16 ANE experiment compiled but
  aborted on the first generator call with Apple's MPSGraph code -19 assertion.
  Earlier ANE stages completed successfully; this is isolated to the generator.
- Source synthesis and 20-point STFT/iSTFT use native CPU math. Independent
  Gaussian source channels project to a single Gaussian whose variance is
  `sigma² * sum(weight²)` before tanh. The normal runtime uses that equivalent
  distribution to reduce RNG work; explicit original Gaussian fixtures retain
  the nine-channel calculation.
- The released phase-locking filter uses native 1,024-point FFTs, the original
  256-sample hop, 33-frame periodic-Hann smoothing, bins 86 through 341 and
  pitch threshold `>60`. Native FFTs replace dense DFT basis convolutions.
  Smoothing uses Accelerate cross-correlation, preserving kernel orientation.

The compact mixed bundle is about **12.3 MB**, including four `.aimodel` assets,
CPU weights/layout, metadata and license. Fixtures and generated audio are
excluded. ANE stages use W8A16, the GPU generator uses W16A16, and CPU arithmetic
remains FP32. The smaller all-neural-W8 candidate is 11.2 MB but has a slower
GPU generator on this M3; the mixed bundle is the selected candidate.

Shapes are 96 token slots (including boundaries), 192 acoustic frames (4.8 s),
and 23,072 aligned spectral positions. Padding is excluded from utterance-wide
normalization and masked between convolutions. The low-level phoneme API throws on excess capacity. The common text/synthesis
interfaces include a native English frontend and retain all input while planning
chunks. An acoustic-capacity failure retries smaller parts before audio for that
unit is delivered. Numerical authoring controls still use original Misaki.

## Swift and CLI

```swift
let bundle = try ParadeeModelBundle(directory: modelDirectory)
let runtime = try ParadeeSynthesizer(bundle: bundle)
try await runtime.prepare()
let result = try await runtime.synthesize(TTSRequest(.text("A gentle breeze moves through the trees.")))
// result.pcm: 24 kHz mono Float samples
try await runtime.unload()
```

`tts-coreai-bench` selects the specialized runtime from bundle metadata. The
existing Kokoro executable also uses that shared benchmark dispatch. Shipping
library code uses public Apple APIs only.

```sh
python Models/Paradee/export.py --checkpoint /path/to/upstream \
  --source /path/to/author-repo --output /path/to/compact \
  --misaki /path/to/frontend --tokens 96 --frames 192 --precision w8a16 --vocoder-precision fp16 \
  --cpu-fp16-storage --fp32-normalization
swift build -c release --product tts-coreai-bench
.build/release/tts-coreai-bench --model /path/to/compact \
  --phonemes 'həlˈO.' --output /path/to/result.json --runs 5
```

The source checkpoint is pinned for provenance to
`f662642d44c03c17588e4176469c54d462c0b623`; author code is
`9c8b4d7504cbee7e64de2d0341bb690f0b0ab708`. Export imports the author's model
definitions directly, with their original weights. The phase-filter reference
loads class definitions without executing the upstream training/export CLI.
Dependencies match the Kokoro authoring environment; ONNX Runtime supplies an
independent control. Original model/source licenses are Apache-2.0.

[Performance, memory, numerical qualification and FluidAudio controls](../../Benchmarks/Paradee/README.md).
