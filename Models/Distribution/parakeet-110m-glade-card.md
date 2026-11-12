---
license: cc-by-4.0
language:
- en
base_model: nvidia/parakeet-tdt_ctc-110m
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
tags:
- core-ai
- coreml
- apple-neural-engine
- quantized
---

# Parakeet TDT–CTC 110M for Core AI

Apple Neural Engine conversions of [NVIDIA's Parakeet TDT–CTC 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m). Each Core AI profile supports **TDT and CTC decoding from the same encoder**, with native token and word timings. Compiled Core ML graph bundles are also available for Mac, iPhone and Apple Watch.

The English model has a 17-layer, 512-wide FastConformer encoder, a one-layer 640-wide LSTM TDT predictor, and a separate CTC head. These conversions preserve the original weights without retraining. W8A16 compresses learned acoustic matrices; sensitive convolution outputs and relative-position projections retain FP16 precision. The TDT graph uses FP16; the optional CPU predictor uses the original FP32 weights.

## Bundles

Download one complete directory, including its metadata and sidecars:

| Directory | Framework | Chunk policy | Encoder positions | Download |
| --- | --- | --- | ---: | ---: |
| [fast/](fast) | Core AI | Fixed cuts, up to 15 seconds | 192 | 144.7 MB |
| [quality/](quality) | Core AI | Fixed cuts, up to 120 seconds | 1,504 | 149.7 MB |
| [coreml-macos/](coreml-macos) | Core ML · macOS | Fixed cuts, up to 15 seconds | 192 | 141.3 MB |
| [coreml-ios/](coreml-ios) | Core ML · iOS | Fixed cuts, up to 15 seconds | 192 | 141.3 MB |
| [coreml-watch/](coreml-watch) | Core ML · watchOS | Fixed cuts, up to 15 seconds | 192 | 141.3 MB |

Fast favors throughput. Quality provides more context and had lower WER on the tested speech, at a substantial runtime cost. This is a result on one recording, not a broad accuracy ranking. Both retain full bidirectional attention within each chunk; longer recordings are processed through contiguous chunks without dropping samples. These chunk lengths are distribution policies, not the upstream model's maximum supported context. There is no VAD or silence removal in these policies.

Core AI requires a physical Apple device with macOS/iOS 27 and Core AI support and distributes source `.aimodel` assets. Each Core ML platform directory contains `.mlmodelc` graphs compiled with Xcode 27 for deployment target 27.0. Load those graphs directly; Core ML still performs device specialization during loading. The original authoring packages are available under [coreml/](coreml).

The Core ML source graphs were qualified on macOS/iOS/watchOS 27.0.1. The compiled distributions were added October 10, 2026, with weight files verified against the published sources and a macOS CPU load/prediction check. Their iPhone and Watch loads have not been remeasured. The earlier performance and quality results describe the October 1 qualification; subsequent measurements are dated separately. Core AI could not execute the model on the tested Watch release; Core ML CPU+ANE did.

## Measured Core AI performance

JFK's **“We choose to go to the Moon”** speech: a **20-second excerpt** and the complete **18 min 15 s recording (1,095.32 seconds)**. RTFx is audio seconds divided by inference seconds; higher is better. Release runtimes, three-run medians after preparation and a separate warmup. Timing includes bounded audio reading, chunking, frontend, acoustic predictions, decoding, native timing construction and ordered delivery. Model preparation and report serialization are excluded.

| Device | Profile | Mode | 20s inference | 20s RTFx | Full inference | Full RTFx |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M3 MacBook Air, 16 GB | Fast | CTC | 19.3 ms | 1,035× | 0.613 s | 1,787× |
| M3 MacBook Air, 16 GB | Fast | TDT | 73.3 ms | 273× | 0.684 s | 1,602× |
| M3 MacBook Air, 16 GB | Quality | CTC | 115.3 ms | 173× | 1.172 s | 935× |
| M3 MacBook Air, 16 GB | Quality | TDT | 127.5 ms | 157× | 2.354 s | 465× |
| iPhone 15 Pro Max | Fast | CTC | 21.6 ms | 926× | 0.700 s | 1,565× |
| iPhone 15 Pro Max | Fast | TDT | 69.3 ms | 289× | 0.849 s | 1,291× |
| iPhone 15 Pro Max | Quality | CTC | 123.5 ms | 162× | 1.362 s | 804× |
| iPhone 15 Pro Max | Quality | TDT | 136.3 ms | 147× | 2.839 s | 386× |

macOS 27.0.1 (26A434), iOS 27.0.1 (24A446). Each acoustic prediction contains one chunk; the runtime maintains up to four concurrent requests. This is concurrency, not a four-chunk encoder tensor batch. TDT uses CPU decoding for at most two chunks and a batched ANE predictor for larger recordings. CTC does not load the recurrent predictor.

The final Core AI packages reproduce their qualified Mac transcripts exactly. Fast phone timings are from the equivalent graphs before compiler source-location metadata was stripped; their graph signatures, operations and weights were preserved, and the stripped packages were remeasured on Mac. Quality was measured from the final package on both devices. Every timed repetition reproduced its own tokens and retained every sample. Quality transcripts differ slightly between Mac and iPhone; normalized WER on this recording was:

| Profile | Mac CTC | Mac TDT | iPhone CTC | iPhone TDT |
| --- | ---: | ---: | ---: | ---: |
| Fast | 4.50% | 4.14% | 4.50% | 4.14% |
| Quality | 3.06% | 2.93% | 3.33% | 3.02% |

WER uses the benchmark's reference transcript, Whisper English normalization and ordinary word edit distance (2,220 reference words). It includes chunk-boundary errors. Native timings are finite, ordered and bounded by the audio, but have not been scored against human-annotated word boundaries.

Complete iPhone traces captured ANE execution in both profiles with zero target-process GPU intervals. Placement demonstrates execution, not arithmetic utilization, memory-bandwidth utilization or energy efficiency. Short runs are particularly sensitive to scheduling overhead.

## Preparation

Preparation includes loading and any specialization requested by Apple's backend. These are **observed first preparations**, not controlled cache-cleared fresh-install guarantees. The underlying compiler cache is opaque; cache state, software and hardware can change the result.

| Device / profile | Observed first preparation | Subsequent cached preparation |
| --- | ---: | ---: |
| M3 / Core AI Fast | About 17.5 s | About 0.03 s |
| iPhone / Core AI Fast | 19.2 s | About 0.05–0.12 s |
| M3 / Core AI Quality | About 57.3 s | About 0.09 s |
| iPhone / Core AI Quality | 64.6 s | About 0.06–0.08 s |
| M3 / Core ML | About 33.1 s | About 0.16 s |
| iPhone / Core ML | About 18.4 s | About 0.27 s |
| Apple Watch Ultra 4 / Core ML | About 58.4 s | About 0.9 s |

The Mac Core AI first observations combine separately measured acoustic and TDT predictor preparation components. A later first load of the packaged Fast assets took 3.16 seconds for the acoustic stages, consistent with reuse of previously compiled backend work; it does not replace the initial observation above. Core ML observations include platform compilation/loading of the source packages where required.

## Core ML bonus

The same portable 15-second source graphs, with four concurrent public asynchronous acoustic requests, CPU+ANE compute units and CPU TDT decoding. One model instance is shared per stage; an eight-chunk refill queue bounds buffered audio. Frontend and decoder run on the CPU and can overlap acoustic work.

| Device | Full CTC inference | CTC RTFx | Full TDT inference | TDT RTFx |
| --- | ---: | ---: | ---: | ---: |
| M3 MacBook Air | 0.634 s | 1,727× | 0.657 s | 1,668× |
| iPhone 15 Pro Max | 0.862 s | 1,270× | 0.919 s | 1,192× |
| Apple Watch Ultra 4 | 4.169 s | 263× | 4.490 s | 244× |

The Watch uses watchOS 27.0.1 (24R365), hardware identifier `Watch8,1`. Mac and iPhone Core ML transcripts match exactly; the Watch differs by one CTC word and one TDT punctuation mark. Its WER is 4.55% CTC / 4.14% TDT. A complete iPhone Core ML TDT capture contains 148 ANE predictions and zero app GPU intervals. Decoder placement differs from the Core AI runtime, so this compares implemented runtimes rather than holding every scheduling choice identical.

## Runtime contract

These are tensor graph bundles, **not standalone audio-to-text model files**. A host runtime must implement the frontend, chunk scheduling, vocabulary decoding and timing assembly. `metadata.json` publishes the geometry, vocabulary, frame rate and numerical conventions; `runtime.json` publishes the recommended policy. Read these files instead of hardcoding profile shapes. Resolve one Hub snapshot for a download, and validate files using Hub-provided hashes.

The frontend expects mono 16 kHz audio, checkpoint preemphasis, its supplied 400-sample symmetric Hann window, a zero-padded 512-point STFT with 160-sample hop, the supplied 80-bin mel matrix, log compression and per-feature sample-standard-deviation normalization.

Each Core AI profile contains:

- `subsampling.aimodel`: padded mel input `[1,1,80,8S]` and three stride masks; returns `[1,512,1,S]` acoustic features.
- `encoder.aimodel`: acoustic features plus `[1,1,1,S]` valid-position mask; returns `[1,640,1,S]` TDT features and `[1,1,1,S]` CTC token IDs. Entrypoint is `frames_S`, where `S` is the profile's published encoder position count.
- `decoder_batch.aimodel`: `batch_16`, `batch_32`, `batch_64` and `batch_128` TDT predictor/joint functions with shared weights. Each lane has independent recurrent state. CTC uses argmax-and-collapse and does not need this asset.
- `decoder.json` / `decoder.f32`: original CPU predictor parameters with offsets and shapes.
- `vocabulary.json`, `mel-filter.f32`, `window.f32`, `LICENSE` and `NOTICE`.

Each compiled Core ML directory contains `subsampling.mlmodelc` and `encoder.mlmodelc`, the same host sidecars, and separate metadata. Select the directory for the host platform and load with CPU+ANE policy. Encoder outputs are named `encoded` and `ctc_tokens`; input/output shapes are fixed at the 192-position geometry. Implement CTC collapse or the supplied CPU TDT predictor outside these graphs. The recurrent decoder is not a separate Core ML model.

Native token and word timestamps use the 80 ms encoder grid. Chunk offsets must be added when assembling a complete recording. Blank ID is 1,024; TDT duration classes are `[0,1,2,3,4]`. Preserve the source greedy decoding and maximum-symbol policy published in metadata.

## Attribution

Upstream: [NVIDIA Parakeet TDT–CTC 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m), revision `431a349f3051ab85c22b9b7a2741b5fe77065665`. The checkpoint is distributed under [CC-BY-4.0](LICENSE). Conversion and qualification by coder543; see [NOTICE](NOTICE). Quantization and execution layout changes do not constitute fine-tuning. The initial qualification was measured October 1, 2026; subsequent measurements are dated separately.

## M5 Max performance

MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
High Power mode; measured November 9, 2026. Three-pass warm medians on the
full 18-minute 15-second JFK recording using the Release Glade CLI benchmark:

| Bundle | Mode | Processing | RTFx |
| --- | --- | ---: | ---: |
| Core AI Fast | TDT | 0.607 s | 1,805.9× |
| Core AI Fast | CTC | 0.544 s | 2,014.1× |
| Core AI Quality | TDT | 2.108 s | 519.7× |
| Core AI Quality | CTC | 0.988 s | 1,109.1× |
| Core ML | TDT | 0.585 s | 1,871.1× |
| Core ML | CTC | 0.541 s | 2,026.0× |

The timer includes audio reading, fixed chunk planning, the frontend,
transcription and cleanup; preparation and warmup are excluded. Each bundle
uses four concurrent encoder requests. Core AI Fast uses 15-second chunks;
Quality uses 120-second chunks. Core ML uses 15-second chunks, CPU/Neural Engine
compute units and the `fastPrediction` strategy. No new placement trace or
transcript-quality qualification was collected for these timing runs.
