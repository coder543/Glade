---
license: apache-2.0
base_model: ibm-granite/granite-speech-4.1-2b-nar
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
language:
- en
- fr
- de
- es
- pt
tags:
- glade
- coreai
- apple-silicon
- neural-engine
- speech
- non-autoregressive
- ctc
- quantized
---

# Granite Speech 4.1 2B NAR for Glade

Converted model assets and runtime configuration for Glade.

A community conversion of [IBM Granite Speech 4.1 2B NAR](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar) for Glade, using Apple's Core AI APIs and optimized for Neural Engine execution on Apple silicon. The model combines a CTC acoustic encoder with one bidirectional, audio-conditioned transcript-editing pass.

This is a **W8A16** export: most convolution/projection weights are INT8 and activations are FP16. Conformer convolution output projections, normalization parameters, and the embedding table remain FP16. Graphs use ANE-oriented layouts, fused layers, and shared weights across a bounded set of static input shapes. Debug source metadata has been removed.

The repository contains 59 `.aimodel` components, `embeddings.f16`, `tokenizer.json`, model configuration in `metadata.json`. The components cover the encoder, acoustic projector, CTC head, editor, and final vocabulary head. These are portable source assets; Core AI specializes them for the target device on first use, which can take several minutes.

**Requirements:** Apple silicon with macOS 27 or a physical iOS 27 device supporting Core AI. These assets require application-side orchestration, audio preprocessing, CTC collapse, and tokenization; they are not a drop-in Transformers checkpoint. No inference runtime is included here. Use 16 kHz mono audio and bounded chunks (60 seconds or shorter) for longer recordings. The model is intended for final transcription, rather than native streaming.

Converted from upstream revision [`a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar/tree/a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2). Original model by IBM; this community conversion is not an official IBM or Apple release. Distributed under **Apache-2.0**, matching the upstream model. See the upstream model card for training details and limitations.


## Measured performance

M3 MacBook Air (16 GB), macOS 27. The audio is JFK's **“We choose to go to the
Moon”** speech: a 20-second excerpt and the full 18-minute 15-second recording.
The qualified host uses shared encoder/editor shapes and bounded chunks of at
most 60 seconds, with CPU Silero choosing boundaries. Silero is not included
in this repository.

| Speech excerpt | Warm transcription | Audio / elapsed |
| --- | ---: | ---: |
| 20 seconds | 0.408 s | 49.0× |
| 18 min 15 s | 21.90 s | 50.0× |

Medians of three runs after preparation and warmup, including audio reading,
chunk planning, the frontend, encoder, projector, editor and decoding. Preparation
is excluded. Both measurements used macOS thermal state “fair” after compilation.
The full recording retains all samples across 21 chunks. Benchmark-normalized
WER is 52/2,219 (2.34%) against the supplied reference; this is one recording,
not a general or multilingual accuracy evaluation. A separate full-recording
trace recorded 1,844 ANE predictions and zero GPU intervals. Placement is not
a measure of arithmetic utilization.

## Device specialization and loading

For the same 59-component shared-shape source configuration on this Mac:

| Observed preparation | Time |
| --- | ---: |
| First full-model preparation, including recovery of missing editor caches | 24 min 2 s |
| Immediate cached relaunch | 0.775 s |
| Later preparation after further cache-load failures | 19 min 6 s |
| Following cached short-clip launch | 0.762 s |

Preparation includes model loading and compilation requested by Core AI, before
warmup or transcription. These observations do not isolate a clean first-install
compile or the incremental cost of adding shapes. They preceded removal of
authoring debug metadata, which preserves computation but changes artifact
identity. Underlying ANE cache state is not fully observable, and cache loss or
OS/device/application changes can require specialization again. These Mac
measurements are not iPhone startup estimates.

## M5 Max qualification

MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
High Power mode; measured November 9, 2026. The Release Glade CLI benchmark
transcribed the full 18-minute 15-second JFK recording in a three-pass warm
median of **12.825 seconds (85.4× RTFx)**.

This includes bounded audio reading, chunk planning, the frontend, encoder,
projector, editor and decoding; preparation and warmup are excluded. The CLI
uses its default boundary planner. This differs from the explicit CPU Silero
planning used in the M3 control above. ANE was requested; no new placement trace
or transcript-quality qualification was collected for this timing run.

The 59 assets took **19 min 14 s** from the first specialization start to the
last asset's completion. This is an observed preparation interval with caches
preserved, not a controlled cold-cache experiment. Its first-use cost is flagged
for graph/specialization rework; cached loading does not remove that cost.
