---
license: apache-2.0
base_model: Qwen/Qwen3-ASR-1.7B
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
---

# Qwen3-ASR 1.7B for Glade

Converted model assets and runtime configuration for Glade.

Glade conversion of [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
by the Qwen Team, Alibaba Cloud, at source revision
`7278e1e70fe206f11671096ffdd38061171dd6e5`.
The converted weights retain **Apache-2.0** licensing; see LICENSE and NOTICE.
This conversion is not endorsed by the upstream authors.

This repository contains one offline transcription bundle, approximately
**2.7 GB**, using **30-second chunks** and up to **eight independent decoder
lanes**. It prefers ANE for both the audio encoder and autoregressive text
decoder. W8A16 quantization retains selected sensitive tensors in FP16.

Requires physical Apple silicon with macOS 27 or iOS 27. Glade handles the
audio frontend, prompt assembly, greedy generation and tokenization using the
included metadata and sidecars. These `.aimodel` assets do not load through
Transformers or Core ML's `MLModel` API.

## Bundle and semantics

- `subsampling.aimodel` and `audio.aimodel` preserve Qwen's frontend and native
  eight-second offline audio attention windows. Text attention sees all audio
  embeddings within each 30-second chunk.
- Fourteen `text_*.aimodel` assets cover all 28 text layers, two per asset.
  Shared 64-position projections serve prefill and one-/eight-lane decode
  entrypoints without changing attention history. Smaller assets reduce
  observed specialization time compared with seven-layer assets.
- This bundle uses Glade's default ANE preference. The explicit GPU decoder
  override is unavailable for this shared-projection layout; preference does
  not guarantee placement on every device or OS version.
- Compact KV caches start at 512 positions and expand to 1,024 when needed.
  Every valid context position is retained. Exhaustion is an error, not silent
  truncation. Independent chunks do not share decoder history.
- `head.aimodel` projects the vocabulary and returns winning partition/local
  IDs, preserving exact token IDs despite FP16 tensor transport.
- `embeddings.f16`, `tokenizer.json`, `prompts.json`, frontend tensors and
  `metadata.json` complete the runtime. Metadata owns capacities, stage
  boundaries, lane counts, language hints and EOS conventions.

The upstream model supports 30 languages and 22 Chinese dialects. The supplied
prompts include its 30 language choices; automatic language selection is also
possible by omitting the language hint. This conversion has English numerical
and recording regression coverage, not a comprehensive evaluation of all
languages and dialects.

No native word timestamps are produced. Applications that need them can run
[Qwen3 ForcedAligner](https://huggingface.co/coder543/qwen3-forced-aligner-glade)
as a separate, optional pass. Its download, preparation, memory and inference
costs are excluded from the ASR measurements below.

## Measured performance

JFK's **“We choose to go to the Moon”** speech: **18 minutes 15 seconds**
(1,095.32 seconds), divided into 37 contiguous chunks with every input sample
retained. All rows below use this two-layer bundle, eight internal decoder
lanes, one warmup and the median of three warmed measurements. The M3 is a
16 GB MacBook Air.

| Device | Processing | Audio / elapsed | Measured range |
| --- | ---: | ---: | ---: |
| M3 MacBook Air | 42.844 s | **25.6×** | 42.10–50.28 s |
| iPhone 15 Pro Max | 60.109 s | **18.2×** | 59.71–66.04 s |
| iPhone Duo | 27.655 s | **39.6×** | 27.48–35.19 s |

On a MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
the full recording took **24.697 s (44.3×)**, the median of three warm Release
Glade CLI passes in Automatic power mode measured November 9, 2026. This measurement includes bounded
audio reading and chunk planning as well as transcription; preparation is
excluded. A new hardware placement trace was not collected for this run.

The table was measured October 24–25, 2026. M3 timing includes CPU features, encoder,
prefill, generation and text decoding, and excludes file I/O and preparation.
Phone timing additionally includes bounded audio reading, chunking and output
delivery; preparation is excluded. M3 and Duo runs remained in the nominal
thermal state. The 15 Pro Max remained in the serious thermal state after initial
compilation, including after a two-minute idle cooldown. Its result reflects
that condition.

Peak full-recording memory was **3.42 GB** on M3, combining simultaneous
client and separately attributed ANE allocations, and **5.12 GB** client
footprint on Duo, which already includes its ANE allocation. The 15 Pro Max client footprint peaked at **3.27 GB**.
These are task-attributed memory measurements, not physical residency or an
assurance of another application's memory allowance.

### Preparation

The Duo's fourteen text assets took **357.4 seconds** in total on their first
observed preparations; the unchanged audio and head assets were already
cached. The complete observed load was **357.9 seconds**, and a subsequent
cached load took **0.95 seconds**. The same two-layer layout required
**270.4 seconds** for all 17 assets on the 15 Pro Max; its subsequent
cached load took **0.43 seconds**. A cached M3 load took **0.16 seconds**.

In the Duo comparison, four seven-layer text assets took **532.2 seconds**
across their first observed preparations. Splitting to two layers reduced
that time by **33%**, trading a 24.411-second warmed median (**44.9×**) for
27.655 seconds (**39.6×**) on the full recording. The text layers, attention
history, quantization and chunking policy remain the same.

These are observed preparation intervals rather than guaranteed clean-device
compile times. Core AI can reuse related backend caches and the OS can evict
them. The M3's 73.85-second observed preparation reused related caches and
must not be read as a cold compilation result.

## Qualification

- Original checkpoint tensors were mapped exactly into the native Transformers
  reference, including the tied embedding/head values. Layer checks compared
  hidden states, KV updates and vocabulary decisions, including the compact
  512-to-1,024-position cache transition.
- The earlier M3 and phone full-recording repetitions returned stable token sequences.
  Whisper-normalized transcripts matched the previously qualified reference
  using the same cuts. Case and punctuation can differ across layouts or
  devices without changing that normalized text.
- Whisper-normalized WER was **61/2,220 errors (2.75%)** on this recording,
  equal to the BF16 Transformers/MPS reference using the same cuts. This is
  an English recording regression, not parity with native whole-recording
  recognition or a general accuracy ranking.
- A complete short Duo trace matched **722 model calls** to **722 ANE
  prediction intervals**, with **zero target GPU intervals**. A short M3 trace
  likewise covered **722 expected calls**, all with ANE predictions and no
  target GPU intervals.
  The 15 Pro Max trace also covered **722 expected calls**, each with ANE
  predictions and zero target GPU intervals. Placement evidence demonstrates execution, not ALU
  utilization or energy efficiency.

Download the complete repository snapshot. Source paths, evaluation audio,
reference tensors and compiled device caches are excluded. Hugging Face's
snapshot metadata supplies file hashes for integrity verification.
