# MOSS-TTS Local Transformer v1.5 on the M3 MacBook Air

October 11, 2026; 16 GB M3 MacBook Air, macOS 27.0.1 (26A434).
The [Swift backend and exporter](../../Models/MOSSLocal/README.md) use MLX
for global/local token generation and Core AI for the v2 stereo codec.
Numerical and placement results are in [results-2026-10-11.json](results-2026-10-11.json).

## Runtime

Codec controls use identical 90-frame codes producing 7.2 seconds of audio.
Each follows one complete warmup; GPU reports the median of five complete
passes and ANE the median of three. Timing includes CPU codebook/projection
work and cache updates, excluding preparation and diagnostic/WAV writes.

| Codec | Inference | RTFx |
| --- | ---: | ---: |
| Direct projections, GPU | 1.59 s | 4.53× |
| Split projections, ANE | 1.25 s | 5.76× |

The split ANE codec is approximately **27% faster** in this control.

Complete TTS uses identical text/seed submissions, a complete warmup, then
the median of three measured passes. Two requests are submitted at each lane
cap. Language weights are temporarily staged on the local SSD for measurement.
Both configurations keep their language and codec stages loaded; they do not
overlap computation.

| Codec | Active lanes | Generated audio | Generation | RTFx |
| --- | ---: | ---: | ---: | ---: |
| GPU | 1 | 17.12 s | 17.43 s | 0.98× |
| ANE | 1 | 17.12 s | 16.84 s | 1.02× |
| GPU | 2 | 13.60 s | 8.88 s | 1.53× |
| ANE | 2 | 13.60 s | 8.32 s | 1.63× |

At the same lane cap, code generation and duration match across codec devices.
Across lane caps, FP16 matrix rounding and stochastic sampling produce different
codes/durations, so the aggregate RTFx improvement is not an isolated kernel
speedup. The ANE codec improves complete synthesis by about **3.5%** at one lane
and **6.7%** at two. Most runtime remains in autoregressive token generation.
First CLI preparation took **86 seconds** without a cache purge; preparation
after unloading and reopening the same assets took **2.56 seconds**. These
load measurements are separate from inference and are not a pristine-cache
cold-start claim.

The shared online interface delivered 8.56 seconds in **8.02 seconds (1.07×)**,
with the first 1.28-second packet after **1.45 seconds**. Forcing a language/codec
phase switch every 2.56 seconds took **8.78 seconds (0.98×)**, with first audio
after 2.67 seconds. Both use a zero-second retained tail for this delivery
check and produce **bit-identical PCM**, covering several unload/reload cycles
while preserving the codec's causal state. Applications can retain an audio
tail through the normal online options.

## Codec precision and placement

Both controls decode identical upstream-generated codes: 90 frames producing
7.2 seconds of 48 kHz stereo audio.

| Codec | Waveform RMS error vs native FP32 |
| --- | ---: |
| Direct projections, GPU | 0.23% |
| Split projections, ANE | 0.73% |

The original direct ANE path had **20.44%** waveform RMS
error. Splitting input-channel reductions into groups of 256 and summing their
outputs with a balanced tree reduces accumulated precision loss while retaining
the original matrices. Splitting only the first graph reduced its error from
1.035% to 0.103%; exporting all graphs brought complete-waveform error to 0.73%.

A gated hardware trace captured **138 ANE prediction intervals**, matching
23 groups × 6 blocks, and **zero target-process GPU intervals**.
Some compiler-cache classifications were unavailable; hardware
intervals resolve placement. They establish execution, not ALU utilization.

## Language model and complete synthesis

The upstream Local checkpoint stores about 4.55 billion parameters. Its global
transformer is smaller than MOSS-TTS-v1.5's, but each generated 80 ms frame also
requires **12 sequential local-transformer passes**. The quantized global
matrices, local matrices and audio heads imply approximately **3.93 GB of weight
traffic per frame** if each matrix is read once per use. The older 8B backend's
corresponding estimate is about 4.05 GB. These are weight-streaming estimates,
not hardware bandwidth counters. Halving the checkpoint size does not imply
halving runtime.

The new codec is also substantially larger than the older mono codec: 92
transformer layers rather than 68, with 48 kHz stereo output rather than 24 kHz
mono.

The earlier 8B backend was measured with the same two text/seed submissions,
lane caps, resident execution and median-of-three procedure:

| Backend | Native output | One lane RTFx | Two lanes RTFx |
| --- | --- | ---: | ---: |
| MOSS-TTS-v1.5 | 24 kHz mono | 1.07× | 1.89× |
| Local Transformer v1.5, ANE codec | 48 kHz stereo | 1.02× | 1.63× |

Local is slightly slower in this complete-pipeline comparison despite its
smaller language checkpoint. Output duration can differ between models; these
figures describe each complete native pipeline rather than identical waveforms.

The global matrices use four-bit affine quantization; the local layer and
audio embeddings/heads retain FP16. Final prompt-hidden RMS differs from the
original FP32 reference by **25.43%**. An independent MLX implementation of
the same quantized matrices gives **25.09%** with both FP16 and FP32 arithmetic,
while the Swift/independent FP16 MLX difference is **0.62%**. Promoting the
quantized control's activations and scales to FP32 does not materially reduce
the error. This separates a large quantization gap from the
smaller implementation gap; hidden-state RMS is not perceptual quality.
Teacher checks also cover unequal padded prompts, lane retirement and two
cached local steps. Their errors remain below the 1% diagnostic guard.

Cohere recovered all intended words in the generated short input and three
unequal queued requests. This checks intelligibility and text coverage;
it does not establish unchanged voice similarity or general synthesis quality.
Additional checks recovered every intended word from the current two-lane,
incremental streaming and reference-conditioned outputs.

The FP32 voice encoder differs from upstream CPU FP32 by **0.00043%** hidden
RMS. All **1,080 code IDs** from the 7.2-second reference match exactly.
The public audio-file import path produces those same codes, covering loudness
normalization and final-block flushing. The shared CLI synthesizes speech
with that cached twelve-codebook reference. Speaker similarity has not been
measured independently.

## Source revisions

- [Local Transformer v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5): `be7766a6735b98bd793f7c79fb720b4d0f5d13b8`.
- [Audio Tokenizer v2](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2): `f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169`.
- [Earlier MOSS-TTS-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5): `cdd3b911b1585e3f2dbc7775ef10f9926f58850a`.

Native fixtures explicitly disable the upstream codec's BF16 autocast.
Retained checkpoints, generated audio, fixtures and traces remain in private scratch storage;
the repository contains code and measurement summaries.
