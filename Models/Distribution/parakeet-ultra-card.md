---
license: cc-by-4.0
base_model: moondream/parakeet-ultra
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
---

# Parakeet Ultra — Core AI

Apple Core AI conversion of [Moondream Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra),
a post-trained NVIDIA Parakeet TDT 0.6B V3 model. Source revision:
`73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`.
The weights retain the upstream **CC-BY-4.0** license. See LICENSE and NOTICE.
This conversion is not endorsed by Moondream or NVIDIA.

The repository contains one self-contained bundle. It preserves the model's
native speech head to find pauses, selecting chunks of at most 30 seconds.
All audio is retained, including silence. The speech head runs on CPU over ANE
subsampling features; the acoustic encoder and batched TDT decoder prefer ANE.
No separate VAD model is needed.

Requires physical Apple silicon with macOS 27 or iOS 27 and a model-specific
host runtime. These graphs accept features and recurrent states, not audio
files. The host implements the frontend, chunk planning, greedy TDT loop and
tokenizer using the supplied metadata and sidecars.

## Runtime configuration

- W8A16 encoder with selected sensitive projections retained in FP16; FP16
  batched decoder. Original attention and subsampling masks are preserved.
- One 384-position encoder shape, four concurrent encoder requests and a
  decoder batch capacity of 128 independent chunks.
- The native speech head uses bounded 120-second normalization blocks. The
  chunker selects pauses within the 30-second limit.
- `metadata.json` describes graph conventions; `runtime.json` owns chunking
  and scheduling. Its internal `fast` profile selects the ANE decoder; it does
  not identify a second downloadable variant.
- 8,193 vocabulary entries, blank ID 8,192, durations 0/1/2/3/4 and at most ten
  symbols per acoustic frame. Batched token IDs are represented as an exact
  FP16 partition/local pair: `partition * 2048 + local`.

The model retains V3's 25-language coverage. Native token/word timing uses TDT
emission frames and predicted durations at an 80 ms frame step. The host must
join subwords and attach punctuation without stretching word spans across
silence. These are decoder alignments, not forced alignment.

## Measured performance

JFK's **“We choose to go to the Moon”** speech: a **20-second excerpt** and the
**18-minute 15-second recording**. Three-run warmed medians, excluding model
preparation. Measurements were made September 30, 2026.

| Device | Audio | Processing | Audio / elapsed |
| --- | ---: | ---: | ---: |
| M3 MacBook Air, 16 GB | 20 seconds | 0.192 s | 104.4× |
| M3 MacBook Air, 16 GB | 18 min 15 s | 2.462 s | 444.9× |
| iPhone 15 Pro Max | 20 seconds | 0.218 s | 91.6× |
| iPhone 15 Pro Max | 18 min 15 s | 3.447 s | 317.7× |

The Mac timing includes frontend, encoder and decoding; file reading and
chunk planning are excluded. Native VAD analysis took another **0.325 s** for
the full recording, yielding about **2.79 s / 393×** including that analysis.
Phone timing includes bounded file reading, VAD, inference and text delivery.
Phone runs stayed in nominal thermal state and foreground throughout. This is
one recording, not a general speed or accuracy ranking.

Peak measured full-recording memory was **1.27 GB** on Mac (combined client and
separately attributed ANE allocations) and **1.14 GB** on iPhone (client
footprint, which already includes its ANE allocation).

| Device | Observed initial preparation | Subsequent cached preparation |
| --- | ---: | ---: |
| M3 MacBook Air | 7.26 s | 0.094 s |
| iPhone 15 Pro Max | 65.88 s | 0.68–0.72 s |

Preparation includes the runtime's required functions, not inference. The Mac
already had related experimental assets cached; its 7.26-second result is not
a clean-device compilation estimate. Core AI's underlying cache state is not
fully observable, and OS updates or eviction can cause recompilation.

## Qualification

- The packaged Mac bundle and all three phone runs returned identical tokens
  and native-VAD boundaries for the complete recording, consuming every sample.
- A separate complete phone trace recorded **278 ANE prediction intervals**
  and **zero app GPU intervals**. All 39 encoder and 39 transcription
  subsampling scopes contained ANE work. Overlapping calls make per-stage
  hardware counts non-additive; this establishes placement, not ALU utilization.
- On this recording, Whisper-normalized WER was **54/2,220 errors (2.43%)**,
  matching the source model's error count under the same frozen cut plan.
- Seven public multilingual regression samples matched source token sequences,
  with native timing bounds checked. This is conversion coverage, not a
  comprehensive multilingual accuracy evaluation.
- The quantized speech head is approximate: a 120-second comparison against
  the FP32 source had 0.00247 mean absolute probability error, with six of
  1,500 frames crossing the 0.5 threshold. Native-VAD cuts are not claimed to
  reproduce every FP32 source boundary.

Download the complete repository snapshot. Source locations, evaluation audio,
reference tensors and compiled device caches are excluded. Hugging Face's
snapshot metadata supplies file hashes for integrity verification.
