# Watch Core ML experiments — 2026-10-05

These are experimental Watch bundles using public Core ML APIs. The qualified resident Watch configurations are published under `coreml-watch/` in the corresponding Hugging Face repositories. They
request `.cpuAndNeuralEngine`, use async prediction and default
specialization, and preserve the existing host frontend and decoding/cache
algorithms. Requested compute units and neural-memory allocations do not
establish hardware placement or ANE arithmetic utilization. A separate hardware
trace is required for placement.

The observations below include earlier fastPrediction experiments. See the
[default-strategy preparation comparison](preparation-2026-10-06.md) and
[Watch catch-up scheduling comparison](catchup-2026-10-06.md) for the current
loading policy and measured scheduling tradeoff.

All retained checkpoints, audio, packages, compiled assets and measurement
evidence live under:

```text
/Volumes/aiscratch/sttcoreai-work/experiments/watch-coreml-2026-10-05
```

The resident Watch bundles are published in [Nemotron English](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-coreai/tree/main/coreml-watch), [Nemotron 3 Diarization](https://huggingface.co/coder543/nemotron-3-diarization-coreai/tree/main/coreml-watch) and [Parakeet V2](https://huggingface.co/coder543/parakeet-v2-coreai/tree/main/coreml-watch). Uploaded archive sizes and SHA-256 values were verified against Hub metadata. Source revisions below record
experiment provenance; they are not application download pins.

## Candidate graphs and sizes

Sizes are decimal MB and count portable `.mlpackage` files. CPU decoder sizes
are separate; frontend, vocabulary, metadata, legal sidecars and numerical
fixtures add further storage. Compiled packages and runtime memory have
different sizes.

| Candidate | Portable graphs | CPU decoder | Graph layout |
| --- | ---: | ---: | --- |
| Nemotron 3 Diarization fast32, W8A16 | 103.831 MB | — | Embedding + complete encoder/head |
| Nemotron 3 Diarization fast32, FP16 baseline | 201.024 MB | — | Same two graphs |
| Nemotron English streaming ASR, W8A16 | 608.002 MB | 34.436 MB | Two subsampling graphs + six four-layer encoder stages |
| Parakeet TDT 0.6B v2, W8A16 | 633.901 MB | 34.449 MB | Subsampling + six four-layer encoder stages |

The diarization encoder contains 99,225,992 parameters together with its
embedding graph. Core ML compresses 186 Transformer convolutions to per-channel
symmetric int8 weights while retaining the embedding, projection, upsampler
and classifier in FP16. Its fast32 schedule preserves 32 new encoder positions,
four positions of right context, a 264-position speaker cache and a 40-position
FIFO. Positions are 80 ms; updates produce eight independent speaker
probabilities per 10 ms frame.

The English streaming ASR export preserves the qualified 1.12-second cadence:
14 query positions, 70 positions of projected attention history, causal
subsampling/convolution state and the recurrent CPU RNN-T decoder. Each of its
six stages retains 64 relative-position convolutions in FP16; the final stage
also retains the output projector. Each stage quantizes 44 learned
convolutions. Cutting the encoder into stages does not shorten attention
history or discard audio.

Source checkpoints:

| Model | Repository | Revision |
| --- | --- | --- |
| Diarization | `nvidia/Nemotron-3-Diarization` | `f667ed73aee57d40cc39428eb768b4fd87a0a29e` |
| English streaming ASR | `nvidia/nemotron-speech-streaming-en-0.6b` | `ebe59e5a817142986528bbbee5dba8db7b38ed50` |
| Parakeet | `nvidia/parakeet-tdt-0.6b-v2` | `ae9ad07059c7c739ffaf932226a8fe64ae2620b0` |

## Watch diarization measurement

Release benchmark, watchOS 27.0.1 build 24R365, reported architecture `m12`.
The input is the first 20 seconds of the retained public multi-speaker sample,
16 kHz mono PCM. One warmup precedes one recorded run. The run remains in the
foreground with no lifecycle interruption and thermal state 0 at both ends.

| Observation | Value |
| --- | ---: |
| Observed preparation | 82.863 s |
| Processing 20 seconds | 0.744990 s |
| Processing rate | 26.846× real time |
| Consumed samples | 320,000 |
| Emitted 10 ms frames | 1,999 |
| Sampled peak combined attributed memory during processing | 159.909 MB |
| Client footprint component | 11.257 MB |
| Neural non-footprint component | 148.652 MB |

Processing includes bounded file reading/conversion, frontend, predictions,
persistent cache updates and ordered probability delivery. It excludes
preparation, warmup, JSON and probability-file writing, and has no real-time
waits. The reported rate measures offline throughput; the configured live
update cadence remains 2.56 seconds plus right context.

Preparation loads precompiled watchOS `.mlmodelc` assets and includes any
on-device specialization. This is an observed load, not a controlled cache-purge
comparison. Host compilation was recorded separately: embedding 1.049 s and
encoder 4.161 s. Combined attributed memory sums client footprint and separately
attributed neural non-footprint allocations; it is not total-system peak memory.

A separate completed Watch placement probe establishes ANE execution for the
**fast32 diarization encoder/head graph**. Its result reports success and all 20
fixed-input predictions pass the numerical control (logit relative RMS
0.00191487). The exported hardware intervals contain 20
`encoder_main__Op0_AneInference Prediction` events, one cached-load interval and
one Neural Engine compile interval. This proves execution of the tested encoder
graph; it does not establish placement of the embedding graph or ANE arithmetic
utilization of the complete diarization pipeline.

## Diarization numerical agreement

The independent FP32 source uses Transformers commit
`07338b6c74a578868368e6e549dea83414e4b8cb`. Authoring validation covers 16 source
updates over 40 seconds, including speaker-cache compression. Retained fixture
authoring relative RMS is approximately 2.25–4.98e-7. Core ML CPU replay checks
fixed source-generated inputs at updates 0, 1, 4 and 12.

| Check | Probability relative RMS | Threshold-0.5 disagreement |
| --- | --- | --- |
| FP16 fixed-cache fixtures | 0.000228–0.002811 | Zero |
| W8A16 fixed-cache fixtures | 0.000240–0.007548 | One entry in the compressed-cache fixture |

Both exports' FP16 embedding projection differs from the FP32 source by about
0.0081–0.0086 relative RMS. Fixed-cache replay does not test the recursive effect
of those differences on subsequent cache selection.

The complete Watch 20-second output was compared with an independently
generated source oracle of exactly the same length, including the final
lookahead/partial-stack path:

| Watch/source comparison | Value |
| --- | ---: |
| Probability mean absolute error | 0.0000346092 |
| Maximum probability error | 0.0293272 |
| Threshold-0.5 active-union disagreement | 0% |
| Source and Watch active-frame counts by slot | 896, 466, 477, 161, 0, 0, 0, 0 |

The 20-second recording does not reach speaker-cache compression. The complete
Mac W8A16 40-second run exercises recursive compression and exposes a larger
source discrepancy:

| Region | Frames | Probability MAE | Active-union disagreement |
| --- | ---: | ---: | ---: |
| Before the first compressed-cache input | 2,304 | 0.0000353964 | 0.0434% |
| Compressed-cache inputs | 1,695 | 0.00651599 | 9.4687% |
| Complete 40-second recording | 3,999 | 0.00278223 | 3.7096% |

The full-recording maximum probability error is 0.127111. Source slot 4 is
active for 690 frames, compared with 577 in the Mac W8A16 output. This candidate
therefore needs further recursive-cache qualification before adopting it for
longer recordings. Small fixed-cache conversion errors alone do not establish
streaming stability.

Active-union disagreement counts differing threshold decisions divided by the
union of source/native active decisions. It compares source arrival-order
speaker slots directly. These are numerical source-agreement checks, **not
human-annotated diarization error rate (DER)**, and matching source activity
does not establish actual speaker-count accuracy.

The Mac 40-second run processes audio in 0.227282 s, approximately 176.0× real
time, after an observed 38.398 s preparation. Its processing memory observation
is 517.326 MB combined attributed memory. This is a separate device/backend
observation and does not substitute for the Watch measurement.

## Watch Parakeet TDT baseline

The W8A16 Parakeet 0.6B v2 candidate completes three Release runs of the
20-second JFK excerpt on the same Watch. Its recorded runtime policy is
`one_stage_at_a_time`, with one concurrent acoustic request, six four-layer
encoder stages and a resident subsampling graph. The input is split into
15-second and five-second chunks, preserving all 320,000 samples.

| Observation | Value |
| --- | ---: |
| Observed preparation | 189.680 s |
| Three processing times | 2.617920 / 2.540216 / 2.525403 s |
| Median processing time | 2.540216 s |
| Median processing rate | 7.873× real time |
| Maximum sampled combined attributed memory across the three runs | 165.054 MB |
| Minimum available app memory during processing | 268.352 MB |

Every run remains uninterrupted in the foreground, with thermal state 0 at
both ends. The complete output matches the independent FP32 source's **90 token
IDs, chunk boundaries, consumed sample count and final text** on all three runs.
Native benchmark segments do not retain token frame positions, so this
comparison makes no claim about their equality. It is source agreement on one
recording, not a human-annotated word error rate.

The initial driver invocation raised a reference-schema `KeyError` after
retrieving the completed inference report. The comparison adapter was corrected
to accept the source's chunk records, and the retained result was postprocessed
without another device run. Pure Python checks also cover the existing
benchmark reference schemas.

These times include bounded audio reading/conversion, frontend, cached stage
loads, acoustic predictions, CPU TDT decoding and delivery. Preparation and
warmup are excluded.

The same candidate also completes three runs with all six encoder stages
resident. All three again match the source's 90 token IDs, chunk boundaries,
consumed samples and final text, remain uninterrupted in the foreground, and
record thermal state 0 at both ends.

| Resident observation | Value |
| --- | ---: |
| Observed cached preparation | 2.325 s |
| Three processing times | 0.780807 / 0.795662 / 0.789909 s |
| Median processing time | 0.789909 s |
| Median processing rate | 25.319× real time |
| Speedup over the median one-stage run | 3.216× |
| Neural attribution immediately after preparation | 689.914 MB |
| Client footprint immediately after preparation | 43.927 MB |
| Maximum sampled neural attribution across timed runs | 721.371 MB |
| Maximum sampled client footprint across timed runs | 52.283 MB |
| Maximum sampled combined attributed memory across timed runs | 773.654 MB |
| Minimum available app memory across timed runs | 262.290 MB |
| Warmup combined attributed peak / minimum app headroom | 773.932 / 262.011 MB |

The 2.325-second resident preparation reuses device specialization caches. The
earlier 189.680-second first preparation includes specialization; these loads
do not isolate a policy-dependent cold-start difference. Reported app headroom
is `os_proc_available_memory`, not system free RAM, and the separate neural
attribution is outside the client's footprint. Requested CPU+ANE operation and
these memory observations do not establish executed placement.

A separate first-stage placement probe does establish ANE execution for
**Parakeet `encoder_0`**. All 20 fixed-input predictions pass the numerical
output check. The `ane-hw-intervals` trace records 20
`encoder_0_main__Op0_AneInference Prediction` intervals, one cached-load interval
and one Neural Engine compile interval. This identifies placement of the
tested four-layer graph only; the remaining encoder stages, subsampling and
CPU decoder are not covered by that probe.

## Watch English streaming ASR measurement

The resident W8A16 English runtime completes three Release runs of the same
20-second JFK excerpt on the Watch, retaining both subsampling models and all
six four-layer encoder models. Immutable FP16 outputs carry hidden activations
and attention/convolution caches directly between public Core ML predictions;
the recurrent RNN-T decoder runs on the CPU. The configured streaming cadence
remains 1.12 seconds.

| Observation | Value |
| --- | ---: |
| Observed preparation | 65.269 s |
| Three processing times | 2.427741 / 2.389299 / 2.402311 s |
| Median processing time | 2.402311 s |
| Median processing rate | 8.325× real time |
| Consumed samples / encoder updates per run | 320,000 / 18 |
| Maximum sampled client footprint across timed runs | 83.986 MB |
| Maximum sampled neural attribution across timed runs | 623.706 MB |
| Maximum sampled combined attributed memory across timed runs | 707.692 MB |
| Minimum available app memory across timed runs | 230.587 MB |
| Warmup combined attributed peak / minimum app headroom | 707.807 / 230.472 MB |

All three runs and warmup match the independent FP32 source's **84 token IDs,
84 token frame positions, consumed sample count and final text**. The complete
18-update sequence includes attention-cache rollover and the final padded
update. Every run remains uninterrupted in the foreground and records thermal
state 0 at both ends. This establishes source agreement for this recording,
not human-annotated word error rate or simultaneous ASR/diarization performance.

Processing includes bounded audio reading/conversion, frontend, persistent
caches, predictions, CPU decoding and output delivery. Preparation, warmup and
result serialization are excluded; no real-time waits are inserted. Preparation
loads precompiled watchOS graphs and includes any on-device specialization.
App headroom and separate neural attribution have the same scopes as the
Parakeet observation above.

A separate successful placement probe tests **only `encoder_0`**, the first
four-layer encoder graph. It validates all four outputs on 20 predictions and
reports `complete`, `success` and `output_correct` as true. Instruments'
`ane-hw-intervals` export records 20
`encoder_0_main__Op0_AneInference Prediction` intervals and one cached-load interval.
This is positive evidence of ANE execution for the tested graph. It does not
establish placement of the other five encoder stages, subsampling models or
CPU decoder, nor ANE arithmetic utilization for the full pipeline.

## Mac English streaming ASR check

The complete Core ML pipeline, with all encoder stages resident, consumes all
320,000 samples of the 20-second JFK excerpt in 18 encoder updates. It returns
the same **84 token IDs and token frame positions** as the independent FP32
source. This compares the complete recording, including the final padded
update, rather than inferring correctness from coherent text.

| Observation | Value |
| --- | ---: |
| Resident preparation | 38.576 s |
| Resident processing, 20 seconds | 0.874067 s |
| Processing rate | 22.882× real time |
| Processing combined attributed memory observation | 2,726.529 MB |

The resident run establishes functioning source parity on this input. It does
not establish a Watch memory budget or general transcription accuracy. Stage
authoring checks independently cover 12 updates, including attention-cache
rollover, with approximately 1.03–3.32e-6 encoder relative RMS against the source.

A separate `one_stage_at_a_time` attempt was cancelled after a stack sample
showed repeated CPU weight dequantization during the 108 model loads required
by this recording. It has **no valid completed processing time** and must not
be included in throughput comparisons. Its cancellation record and attempted
runtime policy are retained.

Reusing the fixed Core ML input tensors reduces the median 20-second processing
time to 0.491502 seconds across three resident runs, or 40.692× real time. That
is 1.778× faster than the earlier 0.874067-second resident observation. Every
run preserves the source's 84 token IDs, token frame positions, consumed sample
count and text. The two subsampling graphs, six four-layer encoder stages,
70-position attention history and CPU RNN-T decoder remain in the pipeline.

The optimized runtime also completes the full **“We choose to go to the Moon”**
speech: 1,095.32 seconds of audio in 30.228647 seconds, or 36.235× real time. It
consumes all 17,525,122 samples through 979 encoder updates. This establishes a
completed long recording; an independent full-recording source or human
accuracy comparison has not been performed.

| Tensor-reuse observation | 20-second runs | Full speech run |
| --- | ---: | ---: |
| Observed preparation | 42.940 s | 40.517 s |
| Processing times | 0.491502 / 0.491780 / 0.488299 s | 30.228647 s |
| Encoder updates per run | 18 | 979 |
| Maximum sampled client footprint | 1,556.695 MB | 1,559.989 MB |
| Maximum sampled neural attribution | 1,197.048 MB | 1,197.048 MB |
| Maximum sampled combined attributed memory | 2,753.743 MB | 2,757.036 MB |

The full recording executes 54.4 times as many updates while its observed
combined peak is only 3.293 MB above the largest short-run peak, with identical
neural attribution. Together with the fixed cache shapes, this is consistent
with bounded retained tensor state on this recording. These are separate
50-millisecond sampled runs, so they do not prove an endless stream has no
growth or capture every transient allocation. “Resident” describes retaining
the `MLModel` objects; neural ledger attribution can include Core ML caches
outside the client footprint and does not prove physical weight residency or
executed device placement.

## Reproduction and retained evidence

Repository code:

- [Diarization exporter](../../Models/NemotronDiarization/export_coreml.py),
  [Core ML fixture validator](../../Models/NemotronDiarization/validate_coreml.py)
  and [runtime](../Device/CoreMLDiarizationBenchmark.swift).
- [English streaming exporter](../../Models/Nemotron/export_coreml_watch.py),
  [fixture validator](../../Models/Nemotron/validate_coreml_watch.py) and
  [runtime](../Device/CoreMLNemotronStreamingBenchmark.swift).
- [Parakeet exporter](../../Models/Parakeet/export_coreml_watch.py),
  [fixture validator](../../Models/Parakeet/validate_coreml_watch.py) and
  [runtime](../Device/CoreMLParakeetTDTBenchmark.swift).
- [Device harness](../Device/run_device.py). Self-contained Core ML bundles are
  selected through `--model`; `--cpu-only` requests the alternate CPU policy.

Files below are relative to the aiscratch experiment root above:

| Evidence | Retained location |
| --- | --- |
| Watch diarization result, preparation, lifecycle, memory and probabilities | `diarization-watch-short/result.json`, `result.json.preparation.json`, `result.json.probabilities.f32` |
| Watch/source exact 20-second comparison | `diarization-watch-short/source-agreement.json`, `diarization-source-20s.json`, `diarization-source-20s.probabilities.f32` |
| Successful Watch diarization encoder ANE execution probe | `diarization-watch-ane-trace-valid/result.json`, `diarization-watch-ane-trace-valid/control.trace` |
| Source/authoring fixtures and Core ML CPU replay | `diarization-fast32-{fp16,w8a16}/reference.json`, `diarization-{fp16,w8}-source-agreement.json` |
| Mac recursive 40-second comparison | `diarization-mac-40s.json`, `diarization-mac-40s-source-agreement.json`, `diarization-mac-40s-source-regions.json` |
| Independent 40-second probabilities | `diarization-source-40s.probabilities.f32` |
| Portable and compiled diarization candidates | `diarization-fast32-{fp16,w8a16,mac,watch}` |
| Host platform compilation | `diarization-platform-compile.json`, `nemotron-platform-compile.json` |
| Complete Mac English streaming/source result | `nemotron-mac-resident-20s.json`, `nemotron-streaming-w8a16/reference-transcript.json` |
| Mac tensor-reuse timings and exact short source comparison | `nemotron-mac-resident-reuse-20s.json`, `nemotron-mac-resident-reuse-20s-agreement.json` |
| Complete Mac English streaming full speech run | `nemotron-mac-resident-reuse-long.json` |
| Watch English resident three-run timing, memory, lifecycle and source comparison | `nemotron-streaming-watch-resident/result.json`, `nemotron-streaming-watch-resident/comparison.json` |
| Successful Watch English first-stage ANE execution probe | `nemotron-watch-ane-trace/result.json`, `nemotron-watch-ane-trace/control.trace` |
| English stage numerical checks | `nemotron-streaming-w8a16/reference.json`, `nemotron-coreml-cpu-validation.json` |
| Cancelled encoder-reload attempt | `nemotron-low-memory-aborted.json`, `nemotron-runtime-low-memory.json` |
| English portable and compiled candidates | `nemotron-streaming-{w8a16,mac,watch}` |
| Parakeet graph sizes/provenance and CPU fixture replay | `parakeet-v2-w8-staged/reference.json`, `parakeet-v2-coreml-cpu-validation.json` |
| Watch Parakeet three-run baseline and postprocessed source comparison | `parakeet-v2-watch-short/result.json`, `parakeet-v2-watch-short/comparison.json` |
| Watch Parakeet resident comparison | `parakeet-v2-watch-resident/result.json`, `parakeet-v2-watch-resident/comparison.json` |
| Successful Watch Parakeet first-stage ANE execution probe | `parakeet-watch-ane-trace/result.json`, `parakeet-watch-ane-trace/control.trace` |
| Model-free reference-schema checks | `driver-segment-schema-check.json` |
| Full physical encoder tensor for the separate execution/placement probe | `probe-fixture/fixtures.json`, `probe-fixture/fixture-info.json` |
| Incomplete 60-second Watch encoder trace attempt | `diarization-watch-ane-trace/result.json`, `diarization-watch-ane-trace/trace-start.json`, `diarization-watch-ane-trace/control.trace` |

The execution probe reference contains one authorized CPU prediction across all
352 physical encoder positions. It supports a placement/conformance trace;
valid-prefix source qualification and complete-recording comparisons remain
separate evidence.

The first traced encoder probe successfully launched the Watch process and
confirmed the recording-start notification after 7.710 seconds. Its hardcoded
60-second recording limit ended before the encoder preparation could finish;
the separate complete diarization run observed 82.863 seconds of preparation.
The retained probe reports `complete: false` and `success: false`, with no
numerical result, so it is invalid as an execution or numerical control. This
was a recording-duration bug, not evidence of a connection failure. The probe
driver now accepts positive `--trace-seconds`, defaulting to 240 seconds, to
include preparation in the recording window.
