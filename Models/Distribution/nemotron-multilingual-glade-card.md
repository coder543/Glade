---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/nemotron-3.5-asr-streaming-0.6b
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
language: ["ar", "bg", "cs", "da", "de", "en", "es", "et", "fi", "fr", "hi", "hr", "hu", "it", "ja", "ko", "nb", "nl", "pl", "pt", "ro", "ru", "sk", "sv", "tr", "uk", "vi", "zh"]
tags: [glade, core-ai, apple-neural-engine, streaming, quantized]
---

# Nemotron 3.5 Multilingual for Glade

Converted model assets and runtime configuration for Glade.

Glade assets using Apple Core AI APIs, derived from [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e), revision `ea30d66debe3740a08b573244286791d423d6b3e`.
Targets physical Apple silicon devices running macOS 27 or iOS 27. These are source `.aimodel` assets that specialize on the device, not Core ML models or precompiled device-specific binaries.

The bundle contains an ANE-oriented W8A16 streaming encoder, FP16 causal subsampling, FP16 ANE-oriented recurrent predictor and vocabulary graphs, vocabulary and frontend coefficients. Each update consumes **1.12 seconds** of new 16 kHz mono audio. Attention, convolution, subsampling and recurrent decoder state persist across updates. The selected encoder has one input shape; the smaller subsampling asset shares weights between initial and subsequent entry points. Runtime geometry and language prompts are in `metadata.json`.

These are model assets, not a standalone application. A host must implement continuous feature extraction, preserve the graph states, and run greedy recurrent decoding using the provided data. Token emission frames are not qualified word-boundary alignments.

## Measured performance

M3 MacBook Air, 16 GB, macOS 27, Release host runtime. JFK's **“We choose to go to the Moon”** speech: a 20-second excerpt and the full **18 minutes 15 seconds** (1,095.3 s). Medians of three runs after one warmup; preloaded PCM, no realtime pauses. Includes feature extraction, all graph calls, recurrent decoding, partial transcript retrieval and final flush. Excludes loading and file I/O. Higher RTFx is faster.

| Runtime | 20s excerpt | Full speech | Full RTFx |
| --- | ---: | ---: | ---: |
| Glade | 0.300 s | 17.097 s | 64.1× |
| FluidAudio 1.12s | 0.444 s | 25.258 s | 43.4× |

Observed complete preparation: **26.54 s**, followed by **0.061 s** cached preparation in a new process. These include loading and any requested specialization, before warmup. Opaque driver caches may reuse related work; these are not guaranteed pristine-install compilation times.

A separate warmed short trace captured **435 ANE predictions across 435 graph calls**, with zero target-process GPU intervals. This establishes ANE participation in those calls, not arithmetic-unit occupancy or the absence of CPU work. No energy-use claim is made.

The FluidAudio multilingual bundle declares 42 history positions; this conversion preserves the official Transformers configuration with 56 past positions. This is a runtime comparison with that context difference, not a controlled comparison of identical graphs.

## Measured iPhone performance

iPhone 15 Pro Max, iOS 27 build 24A437, Release runtime. Three-run medians after
warmup, nominal thermals and no real-time pauses, using the same Moon speech.
Includes bounded WAV reading/conversion, continuous frontend, persistent encoder
and decoder state, partial transcript delivery and final flush. Preparation,
warmup and writing reports are excluded; traced runs are separate.

| Input | Processing | RTFx |
| --- | ---: | ---: |
| 20 seconds | 0.386 s | 51.8× |
| 18 min 15 s | 21.785 s | 50.3× |

First observed complete preparation: **29.37 s**; subsequent
preparation: **0.082 s**. This includes any requested device
specialization and loading; underlying cache reuse is not fully observable.

The full-recording placement trace contains **8,442 ANE predictions across
8,442 graph calls**: 979 encoder, 979 subsampling, 5,506 predictor-step and
978 standalone joint calls. No target-process GPU intervals were observed.

Short-clip token IDs match the qualified Mac output. Full-recording tokens differ
but are stable across all phone runs. Whisper-normalized WER is **3.20%
(71/2,220)** on the phone, matching the Mac and independent FP32 source score.
Under the benchmark's simpler normalization, the phone has 124/2,219 errors
versus 122 on the Mac and 121 for FP32. Phone testing here covers English with
an explicit English prompt; the multilingual source checks below were run on Mac.

The trace reported log-stream drops, but all expected encoder/subsampling scopes
and the complete timed recording were recovered; the counts above describe the
captured graph/hardware intervals. Placement evidence does not measure ALU
occupancy or energy use. Host orchestration/frontend work remains on the CPU.

## Accuracy and source

Official source: Transformers 5.16.0 FP32 CPU/SDPA streaming generation from the pinned NVIDIA weights. Full-speech Whisper-normalized WER is **3.20% (71/2,220)** for this bundle and **3.20% (71/2,220)** for the official FP32 source. Reference text: [stt-bench-matrix](https://github.com/coder543/stt-bench-matrix/blob/4689df1aec5dd0e96b223caf3a9a176675c10fa5/samples/jfk_rice_16k.txt). One recording does not establish a general accuracy ranking.

Short tests span seven languages with automatic and explicit prompts: 11 of 13 cases exactly match source token IDs. The other cases differ in German punctuation and a Chinese character. This is limited conversion testing, not broad multilingual WER validation. The upstream card distinguishes transcription-ready/broad-coverage languages from additional prompt slots intended for adaptation. The projected encoder output exceeded a 5% numerical-error gate, reaching about 17% relative RMS on a diagnostic fixture. An independent FP32 calculation using the same dequantized W8 weights reproduced the amplification; native error against that quantized reference was 0.18–1.99%. Transcript comparisons against the original unquantized source are therefore reported separately from numerical conversion checks.

FluidAudio library revision: `5c51c5c93afff0d89594a2a93c3103e790ba648c`. Converted baseline model revision: `1a41b75758b0337ff67db7d5408280aaaf23074e`. Its source checkpoint identity was not independently verified.

## License

Distributed under [openmdw-1.1](https://openmdw.ai/license/1-1/); see `LICENSE` and `NOTICE`. Hugging Face provides file checksums for each repository snapshot.

## M5 Max performance

MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
High Power mode; measured November 9, 2026. The Release Glade CLI benchmark
processed the full 18-minute 15-second JFK recording in a three-pass warm
median of **10.621 seconds (103.1× RTFx)**.

This uses the quality 1.12-second streaming cadence, with low-latency preview
disabled and no real-time pacing. The timer includes bounded audio reading,
feature extraction, recurrent state updates, model work and final flush/cleanup;
preparation and warmup are excluded. This is broader than the preloaded-PCM M3
timing above. ANE was requested; no new placement trace or transcript-quality
qualification was collected for this timing run. Dual-tier throughput was not
measured on M5 Max here.
