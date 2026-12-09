# MOSS-TTS-v1.5 on the M3 MacBook Air

October 8, 2026; 16 GB M3 MacBook Air, macOS 27.0.1 (26A434).
MLX 0.32.3, MLX-Audio 0.5.8, Core AI Torch 0.4.2. Experimental,
unpublished controls. A [native Swift runtime](../../Models/MOSS/Swift.md)
adds application-facing synthesis; app integration is not claimed.
The subsequent [native memory and phase-switching measurements](NativeMemory.md)
cover mapped weights, continuous batching and codec residency. The copied-weight
memory figures below use different accounting from the new mapped path.
The [shared-interface qualification](../TTS/SharedInterfaces.md) covers all four
TTS backends, incremental recovery, MFA word timings, and the longer original
FP32 codec comparison.

## Synthesis controls

The longer input is the first 180 written words of the public “We choose to go
to the Moon” reference. The native processor produces one 272-position prompt.
The language model receives the complete text and retains all generated history.
Codec chunks preserve the native ten-second causal history; there are no
independently decoded waveform cuts.

| Mac control | Generated audio | Synthesis | RTFx | Accounted peak |
| --- | ---: | ---: | ---: | ---: |
| Initial 4-bit GPU language, BF16 activations; W16A32 codec | 3.76 s | 6.47 s | 0.58× | 7.84 GB |
| Residual-scaled FP16 GPU language; W16A32 codec | 3.44 s | 5.56 s | 0.62× | 7.82 GB |
| Fused projections/control heads and batched sampling; W16A32 codec | 3.92 s | 5.52 s | 0.71× | 7.83 GB |
| **Optimized longer control; streamed W16A16 GPU codec** | **48.40 s** | **37.23 s** | **1.30×** | **8.00 GB** |
| Optimized longer hybrid; public Core AI ANE codec | 48.40 s | 37.91 s | 1.28× | 8.59 GB |

Synthesis includes language inference, delayed-codebook generation and waveform
decoding. Preparation and WAV writing are separate. These initial controls use
one generation each; stochastic implementations/precisions produce different
durations, so their RTFx is not an isolated controlled speedup attribution.
The longer control spends 35.36 seconds generating and 1.87 seconds decoding.
Its median post-prefill update is 52.4 ms; prefill takes 1.50 seconds. Bundle
loading/conditioning preparation from private scratch storage takes about 42 seconds and is
not a measurement of local-SSD loading. Warm-up occurs before synthesis timing.

The directly measured hybrid uses the **same 605 generated code frames** as the
GPU longer control, byte for byte. Its language pass takes 36.47 seconds and its
codec takes 1.43 seconds. The codec saves about 0.44 seconds, while language timing
varies by 1.11 seconds between processes; this does not establish an overall
hybrid speed advantage. Its preparation takes 25.28 seconds, with no MLX codec
loaded and cached Core AI assets. These different loading paths are not cold
specialization comparisons.

Memory is public Mach client physical footprint plus simultaneous neural
no-footprint accounting, sampled every 20 ms from loading through qualification.
GPU allocations are included; RSS alone is unsuitable. MLX allocation peaks
are recorded separately and are not added to the Mach ledger.

The upstream BF16 language/FP32 codec reference ran in an isolated venv on an
NVIDIA GB10 host. It produced 4.24 seconds of audio in 9.12 seconds and peaked
at 24.28 GB CUDA allocations. This supplies numerical fixtures; it is not an
apples-to-apples Mac speed comparison. Source versions were PyTorch 2.9.1+cu130
and Transformers 5.0.0. Reference artifacts are backed up independently of the
disposable remote workspace.

## Numerical checks and placement

- The original model reaches a hidden-state magnitude of **86,528** on the
  reference sequence. Naive FP16 language activations are non-finite. MLP-only
  range scaling does not fix the residual overflow. Scaling the residual stream
  by eight does, without changing the mathematical network or quantized codes.
- With exact source embeddings, final prompt-hidden relative RMS is **6.25%**
  for the 4-bit BF16 control and **6.27%** for the residual-scaled FP16 control.
  These include quantization and backend rounding; they are not perceptual
  quality measurements. Projection fusion changes the same quantized model's
  prompt output by **0.0815% RMS**.
- Identical original codebooks give **0.108% waveform RMS** for GPU FP16 weights
  with FP32 decoder activations, and **0.288%** with FP16 decoder activations.
- The complete public Core AI codec gives **3.14% waveform RMS** against the
  original FP32 four-second fixture. Its median complete pass is **125.36 ms
  (33.82×)**, including FP32 CPU boundaries and cache work. The five-call GPU
  W16A16 control takes **113.07 ms (37.50×)** on the same original codebooks.
- On the longer generated code stream, Core AI takes **1.31 seconds (36.91×)**
  for 48.4 seconds of audio, versus 1.87 seconds in the streamed GPU pass.
  Its waveform differs by **5.05% RMS** from that FP16 GPU rendering; this is
  not a long original-FP32 comparison. Separate component timings must not be
  described as a directly measured hybrid end-to-end result.
- In the full codec trace, **51/51 group calls have one ANE prediction and zero
  GPU intervals**. Hardware intervals establish execution, not ALU occupancy.
  Initial seventeen-asset preparation takes 30.51 seconds; a subsequent cached
  load takes 0.24 seconds. No pristine-driver-cache cold claim is made.
- The original ANE-oriented 4-bit language decode layout falls back entirely
  to GPU: 20 captured calls, zero ANE predictions, 321 GPU intervals. It takes
  **27.01 ms per layer**. A GPU-specific Linear/fused-QKV/SDPA layout improves
  the same one-layer control to **3.45 ms**. This is not a full Core AI language
  implementation or an end-to-end throughput extrapolation.

Cohere recovers the complete short sentence and **all 182 normalized words** of
the longer GPU, separate ANE-codec and directly measured hybrid outputs, with zero normalized word errors. This
checks intelligibility/coverage and includes recognizer behavior; it does not
establish voice similarity, MOS or unchanged quantized perceptual quality.
Cohere revision: `fe70d0d31095b1c02bd6c41a151be854948caa8d`.

The principal runtime cost is the large autoregressive language model. The
working prototype uses GPU for that path. Native delay depth adds 32 positions
to an audio sequence, making short clips particularly unfavorable for RTFx.
The codec is a credible ANE workload but its numerical gap still needs care.
Plain/unfolded layer-scale expressions and a bounded channel-statistics rewrite
did not materially reduce the first-group ANE error; the same group on GPU is
closer to FP32. Failed/non-finite controls are not qualified configurations.

The stored block matrices plus fused audio heads total approximately **4.05 GB**.
One full weight read per 52.4 ms update would imply about **77 GB/s**, against the
M3's 100 GB/s chip-level specification. This is a weight-streaming estimate,
not a bandwidth counter: it omits cache traffic/attention and cannot establish
physical utilization. It nevertheless suggests limited single-stream headroom
from simple arithmetic-kernel improvements after projection/dispatch cleanup.

Weights, generated audio, original fixtures, traces and exact measurements are
retained privately in private scratch storage. Nothing has been committed or uploaded.
