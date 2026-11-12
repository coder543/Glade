---
license: apache-2.0
language: [en, fr, de, es, pt, it, ja]
base_model: ibm-granite/granite-speech-5.0-470m-turboctc
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
---

# Granite Speech 5.0 470M TurboCTC for Glade

Converted model assets and runtime configuration for Glade.

Glade conversion of IBM's multilingual CTC speech recognizer, with native punctuation
and capitalization. It supports English, French, German, Spanish, Portuguese,
Italian and Japanese. Converted from
[1dd23f46f6d4e6eae2531982ba2e33220086dd97](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/1dd23f46f6d4e6eae2531982ba2e33220086dd97).
The upstream model and these converted weights use Apache License 2.0.

Requires Core AI on physical Apple silicon with macOS 27 or iOS 27.
The graph accepts model-specific log-mel/delta features and a validity mask;
it does not accept raw audio. A host frontend and CTC collapse/tokenizer are required.
Weights are int8, activations are FP16; convolution
output projections retain FP16 weights. Static entry points share weights.
Relative attention: fourier.
Relative-position projection weights retain FP16 when
`preserve_relative` is true in metadata; the Fourier form retains every offset
and frequency, with no attention-window or context reduction.
Capacity buckets (50 input frames/second): [3072].
Split longer recordings into bounded utterances without discarding audio.

Source `.aimodel` assets specialize for the device on first use. They are not
precompiled `.aimodelc` assets; compilation and execution placement depend on
the OS/device. Download one Hugging Face snapshot and verify its Hub-provided checksums.

## Measured performance

October 21, 2026, warm Release runs on JFK's “We choose to go to the Moon”
speech. RTFx is input audio duration divided by elapsed processing time.
Preparation and warmup are excluded.

| Device | Audio | Median time | RTFx |
| --- | --- | ---: | ---: |
| M3 MacBook Air, 16 GB | 20-second excerpt | 0.128 s | 156.7× |
| M3 MacBook Air, 16 GB | Full 18 min 15 s | 2.459 s | 445.3× |
| iPhone 15 Pro Max | 20-second excerpt | 0.142 s | 141.3× |
| iPhone 15 Pro Max | Full 18 min 15 s | 3.684 s | 297.3× |

Mac: macOS 27.0.1 build 26A434, five runs, nominal thermal state. Its timer
includes CPU features, graph execution and CTC/tokenizer decoding, excluding
file reading and chunk planning. Phone: iOS 27.0.1 build 24A446, three runs,
fair thermal state with low-power mode off. Its public recording API includes
bounded WAV conversion, quiet-boundary chunk planning and result delivery.
The phone's warmup uses the 20-second excerpt. Full phone passes take 4.811,
3.684 and 3.606 seconds. Both devices use the same 21 lossless chunks, each
at most 60 seconds, with two internal encoder requests allowed in flight.

Separate full-file captures show **21 ANE predictions and zero target-process
GPU intervals on each device**. These establish execution placement for the
measured bundle/OS, not arithmetic utilization or guarantees on other devices.
Host preprocessing and decoding execute on the CPU. Traced times are excluded
from the performance table.

Whisper-normalized WER is **54/2,220 (2.43%) on each device**, versus
**53/2,220 (2.39%)** for the original Transformers 5.16.1 FP32 checkpoint on
identical chunks. Device transcripts can differ despite matching aggregate WER.
The FP32 graph rewrite preserved calibration frame IDs exactly before conversion.
On Mac, seven synthetic language clips preserve the FP32 words in all seven languages;
five transcripts match exactly, while French punctuation and German capitalization
differ. These are limited conversion checks, not a broad accuracy benchmark.

## Preparation

| Device | First observed preparation | Cached preparation |
| --- | ---: | ---: |
| M3 MacBook Air | 95.9 s | 0.070 s |
| iPhone 15 Pro Max | 105.6 s | 0.092 s |

Compiler caches were preserved. These are observed startup costs, not guaranteed
pristine-system cold compilation times. Specialization and placement depend on
the OS/device; cache eviction can require preparation again. The runtime payload
is about **510.6 MB**. Peak sampled client process footprint during the full-file
passes was 862.3 MB on Mac and 873.0 MB on phone; external ANE driver/service
allocations are excluded, so these are not total device-memory figures.

## M5 Max performance

MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
High Power mode; measured November 9, 2026. The Release Glade CLI benchmark
transcribed the full 18-minute 15-second JFK recording in a three-pass warm
median of **2.350 seconds (466.1× RTFx)**, using two concurrent encoder requests.

The timer includes audio reading, quiet-boundary chunk planning, the frontend,
transcription and cleanup; preparation is excluded. This is broader than the
M3 inference timing above. A preloaded-PCM control takes 2.202 seconds
(497.3×), excluding audio reading and planning.

A separate trace using one encoder request at a time contains all 21 frontend
and 21 encoder scopes, with one ANE prediction per encoder call and zero
target-process GPU intervals. This establishes execution for the control, not
arithmetic utilization or the placement of the concurrent timing run. No new
independent transcript-quality score is claimed for these timings.
