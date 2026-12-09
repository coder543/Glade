# Paradee-8M on M3

This report records **v1.0** measurements from October 2026. The current
[Paradee implementation](../../Models/Paradee/README.md) targets v1.1.

October 8, 2026, M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), Swift 6.4,
Release builds. Model and code remain experimental/unpublished. The independent
Core AI implementation was developed and passed its first full-transcript
Cohere check before FluidAudio's control was added. FluidAudio was unchanged;
its public API supplied the control. Its graph and host pipeline were inspected
after qualification to audit the unexpectedly slow local result.

## Warm synthesis

Identical original Misaki IPA, the single `af_heart` voice, speed 1. Neural
prediction, host expansion, recurrence, source, FFTs and phase correction are
included. G2P, model preparation and WAV writing are excluded. No teacher-duration
override is used in the table. Sentence results are five-run medians after a
warmup; full-transcript results are complete warm passes.

| Runtime | 4.525-second sentence | RTFx | Full source transcript | RTFx |
| --- | ---: | ---: | ---: | ---: |
| **Core AI, compact mixed bundle** | **38.7 ms** | **116.9×** | **8.43 s** | **95.6×** |
| Same Core AI bundle, CPU-only | 48.8 ms | 92.6× | 10.83 s | 74.4× |
| FluidAudio int8, default CPU-only | 205.2 ms | 22.0× | 47.37 s | 17.0× |
| FluidAudio int8, CPU+ANE | 204.8 ms | 22.1× | 47.80 s | 16.9× |
| Released int8 ONNX, CPU, one thread | 291.6 ms | 15.5× | Not measured | — |
| Released FP32 ONNX, CPU, one thread | 275.7 ms | 16.4× | Not measured | — |
| Released FP32 ONNX, CPU, eight threads | 182.0 ms | 24.9× | Not measured | — |

The sentence is “Hello, this is a test of speech synthesis on the Apple Neural
Engine.” A separate five-run Core AI verification after public cache reset
measured 37.4 ms (121.0×). Full-file verification measured **8.56 s (94.1×)**,
about 1.6% slower than the initial complete run, with identical token durations,
audio length and byte-identical generated WAVs.

The default Core AI run is hybrid: ANE text/prosody/acoustic, GPU generator and
native CPU recurrence/signal processing. An explicit public `.cpuOnly` override
on the **same bundle** reaches **74.4×** for the full pass; hybrid execution is
about **1.29× faster**. CPU-only preserves every input chunk and produces
13 min 25 s of audio. Backend rounding changes total predicted duration by
four 25 ms frames relative to hybrid. Its separate Cohere round trip was not
measured. The CPU-only result shows that the local advantage over FluidAudio
also comes from graph construction and native signal processing, rather than
accelerator placement alone.

The full source is the complete 2,201-word “We choose to go to the Moon” speech
reference from stt-bench-matrix revision `454f8edb6bf69b9c6630bafadda1da0c0a919614`.
All runtimes receive the same 240 bounded phoneme chunks from the Kokoro long-form
experiment. Core AI produces **13 min 25 s**, FluidAudio **13 min 27 s**; each
RTFx uses its own generated duration. Duration differences are predicted-frame
rounding differences, not omitted input. Canonical phoneme coverage is identical.
Audio is written incrementally with no artificial gaps or crossfades.

Core AI is about **5.3× faster on the sentence** and **5.6× faster on this complete
shared-plan pass** than FluidAudio's default. These measurements are specific to
this M3, input and chunk plan. FluidAudio's documented M5 measurements are not
substituted for local controls. FluidAudio revision:
`0c0f113e8db4b862b19a99ce9fd7c9da73324f5f`; its model repo is
`FluidInference/paradee-8m-coreml`, observed revision
`bb38cf32d9b4ac06006be67797995b2dab0751f0`.

## Audit of FluidAudio's M5 Pro claim

FluidAudio's [model card](https://huggingface.co/FluidInference/paradee-8m-coreml)
reports roughly 150× on M5 Pro CPU for the two models, versus 20× for released
FP32 ONNX on one thread. Its [SDK documentation](https://github.com/FluidInference/FluidAudio/blob/0c0f113e8db4b862b19a99ce9fd7c9da73324f5f/Documentation/TTS/Paradee.md)
reports about 100× including the English frontend. These are different hardware,
inputs and timing scopes from the controls above. `.cpuOnly` restricts Core ML to
the CPU; the M5 GPU's Neural Accelerators cannot explain a run with that policy.

The 22× M3 result survives the following controls:

- Paradee SDK files are identical to release v0.17.7 (peeled commit
  `503b4bd1bbf7220882de39fe8ae6716aae4132da`), and all nine downloaded int8 model
  files match HF's recorded checksums.
- Direct public Core ML calls, with inputs already prepared, take **206.0 ms
  (22.0×)**. Median text prediction is 8.6 ms, acoustic prediction 197.4 ms;
  unpacking, expansion, Gaussian generation and packing add about 1.3 ms.
- A longer 411-token utterance produces 24.23 seconds of audio. The two
  predictions take **1.17 s (20.7×)**; this does not recover the claimed speed
  by amortizing short-input overhead. One-thread FP32 ONNX on the same phonemes
  produces 24.25 seconds in **1.54 s (15.8×)**.
- Public Core ML `fastPrediction` specialization gives **22.0×**; the FP32
  Core ML variant gives **22.3×**. Neither weight precision nor that hint
  accounts for the gap.
- A bounded Time Profiler capture finds **41.3% of sampled CPU execution in
  scalar `powf`**, through Core ML's Espresso elementwise kernel. This is a
  measured local bottleneck, not evidence that the M5 uses the same lowering.

The local one-thread ONNX result is reasonably close to the quoted 20×, but that
does not establish a portable Core ML/ONNX speed ratio. CPU generation, core
count, memory and Apple's operation lowering can affect the runtimes differently.
The exact cause of the M5-to-M3 Core ML disparity remains unproven without a
matched M5 trace. Our 5.6× comparison is against the qualified local default
FluidAudio path, not a claim about every device or their reported M5 results.

## Size, memory and preparation

| Configuration | Distribution | Sentence sampled peak | Full-pass sampled peak |
| --- | ---: | ---: | ---: |
| Core AI compact mixed | **12.26 MB** | **158 MiB** | **169 MiB** |
| Same Core AI bundle, CPU-only | Same files | 85 MiB | 49 MiB |
| FluidAudio int8 model files | 12.79 MB | 490 MiB (CPU) | 1.07 GiB (CPU) |
| FluidAudio CPU+ANE | Same files | 660 MiB | 1.09 GiB |
| Original int8 ONNX | About 9 MB | Process RSS in raw report | — |

Sizes are decimal bytes/MB, excluding fixtures and G2P assets. Memory uses the
same public Mach physical-footprint plus neural-no-footprint sum captured in
each 20 ms sample, including preparation/warmup. External compiler allocations
are excluded. FluidAudio initialization may retain its English frontend assets,
although phoneme synthesis bypasses G2P; these are client-runtime comparisons,
not theoretical weight-size estimates. ONNX's RSS counter has a different scope.

Final Core AI preparation after deleting only these four assets' entries through
public `STTModelCache` took **5.53 s**. Separate cached processes took about
0.10–0.41 s. Cache reset does not prove that every underlying driver cache is cold.
The mixed candidate keeps GPU convolution weights FP16; quantizing that generator
made it slower despite reducing the total bundle from 12.26 MB to 11.23 MB.

## Coherent full-text coverage

Both complete outputs were transcribed by the published Cohere Core AI bundle at
`fe70d0d31095b1c02bd6c41a151be854948caa8d`, using English and normal 35-second
ASR chunks. Whisper English normalization reconciles spoken/written numbers.

| Generated output | Word errors / reference words | Normalized WER |
| --- | ---: | ---: |
| Core AI final | 10 / 2,220 | **0.45%** |
| FluidAudio CPU control | 13 / 2,220 | **0.59%** |

Both coherently cover the complete source, with scattered individual errors and
no missing or repeated passages. This sanity check does not rank small quality
differences or establish perceptual parity with the larger Kokoro teacher.

## Numerical and placement qualification

FP32 padded/channel-first graphs match original-author stage outputs at less
than `1e-6` relative RMS. The native phase-lock filter agrees with the released
dense-DFT reference at **0.0168% relative waveform RMS**, including both chunk
edges. Model-free checks cover unvoiced identity, matched-source phase identity,
Gaussian projection variance and deterministic seeds. Kokoro's existing native
signal qualification remains unchanged and passes after shared helper extraction.

A minimal-environment, recording-start-confirmed trace covers twenty utterances:
text, prosody and acoustic each have **20 ANE predictions, zero GPU intervals**;
the explicitly GPU generator has **zero ANE predictions and 244 GPU intervals**.
These intervals establish placement, not ALU utilization. The direct generator
fixture matches the original spectral output to about **0.030% relative RMS**.
Whole-waveform RMS is not used as a voice-quality metric: small FP16 pitch
differences accumulate phase, even when magnitude and linguistic content agree.

The rejected fully FP16 ANE generator passed authoring and specialization, then
aborted the process on its first inference with MPSGraph code -19. A verbose
diagnostic confirms that text, recurrence, prosody, acoustic and source completed
before the failure. The selected mixed bundle never schedules that failed path.

## Reproduce

See [export/library usage](../../Models/Paradee/README.md). Use
`tts-coreai-bench --chunks PLAN.json` for the complete pass and `--clear-caches`
for model-specific public-cache-reset preparation. The unchanged FluidAudio
control is in `Benchmarks/Kokoro/FluidAudioReference`; add `--paradee`,
`--device cpu|ane`, and optionally `--chunks PLAN.json` to its public phoneme API
harness. `reference_bench.py` measures the released ONNX directly. All loading
and G2P remains outside the warm synthesis clock.

The direct CPU-only Core ML scope audit uses `--paradee-stages`, with optional
`--variant fp32` or `--strategy fastPrediction`. It calls the public model store
and public `MLModel.prediction` without modifying the SDK. Its independently
generated unit-Gaussian noise is for timing/output-validity checks; it is not
used to claim waveform identity with the SDK RNG.

Raw numerical/performance evidence and WAVs are retained privately in private scratch storage;
weights and generated audio are excluded from Git. No HF bundle publication,
phone run or app integration is included.

[Machine-readable results](results-2026-10-08.json).
