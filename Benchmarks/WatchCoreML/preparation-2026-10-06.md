# Watch model preparation experiments

These measurements use public Core ML APIs on the M3 MacBook Air,
macOS 27.0.1 and Xcode 27. They compare first loads from distinct local model
paths without deleting existing application caches. Compilation of `.mlpackage`
to `.mlmodelc` happens separately, before the measured load. They are Mac
measurements, not predictions of Watch preparation times.

The graphs retain the qualified W8A16 model designs. All loads request
`.cpuAndNeuralEngine`. The harness uses async `MLModel.load`; the shipping Watch
runtime currently uses synchronous model construction on its speech actor.

## Specialization strategy

Apple documents `.fastPrediction` as favoring prediction latency at a possible
cost in specialization time, memory and disk space. Its name does not imply
faster loading. See [Apple's prediction guide](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html#fast-predictions).

| First-load configuration | All ten live graphs |
| --- | ---: |
| `fastPrediction`, serial | 93.52 s |
| `default`, serial | 39.60 s |
| `default`, two concurrent loading tasks | 37.84 s |

The ten graphs are two ASR subsamplers, six four-layer ASR encoder stages,
diarization embedding and the complete diarization encoder/head. The parallel
experiment queues the largest graph first. It improves wall time by only 4.5%
relative to default serial loading. The observed async loader largely serializes
preparation; the result does not establish a limit for other loading APIs.

An initial two-graph comparison measured 22.75 s with default and 61.96 s with
fastPrediction. Repeating the same paths loaded both graphs in approximately
0.25 s, demonstrating functioning caching in this experiment.

Selected ASR and diarization fixture outputs have identical SHA-256 hashes
across strategies. A public default compute-plan query prefers ANE for every
mapped nonconstant operation in all six ASR encoder stages and the diarization
encoder. The embedding graph prefers CPU. These are compiler plans; actual
executed placement and whole-pipeline Watch performance still require device
qualification.

Warm timings vary in short measurement windows. Three cached repetitions with
101 predictions each give the following first ASR-stage medians. Order reverses
in the middle repetition.

| Shape / strategy | Warm median range | Median of three run medians |
| --- | ---: | ---: |
| 1.12 s / default | 2.02–2.24 ms | 2.08 ms |
| 1.12 s / fastPrediction | 2.00–2.01 ms | 2.00 ms |
| 560 ms / default | 1.99–2.05 ms | 2.04 ms |
| 560 ms / fastPrediction | 2.00–2.10 ms | 2.01 ms |

This selected-stage experiment finds a roughly 4% median default-strategy cost
for the 1.12 s shape. It is not a full pipeline throughput comparison.

## Shorter cadence

The 560 ms candidate uses the model-native seven-position query and preserves
all 70 positions of projected attention history and recurrent caches. Twelve
FP32 source updates validate the exported computation through history rollover;
encoder relative RMS is approximately 0.9–2.6e-6. Only `encoder_0` is converted
for this specialization probe, so the directory is not a deployable model bundle.

| First encoder stage | Portable package | Default first load | fastPrediction first load |
| --- | ---: | ---: | ---: |
| 1.12 s | 98.04 MB | 2.94 s | 7.11 s |
| 560 ms | 97.92 MB | 3.01 s | 6.67 s |

Halving the cadence provides little specialization benefit in this stage. Warm
stage latency also remains near 2 ms, while 560 ms requires twice as many updates
per second of audio. This does not justify switching the Watch's live cadence
solely to reduce preparation time. The default specialization strategy is the
more promising next device experiment.

## Reproduction and retained evidence

`prepare_models.swift` accepts a manifest with `strategy`, `concurrency` and
`graphs`. Optional `warmIterations` defaults to 11; `inspectComputePlan` performs
an additional diagnostic load after the measured loading interval. Fixture
manifests describe Float32 inputs/expected outputs and logical four-dimensional
shapes. Diarization fixtures can specify a valid time-major output prefix.

The device compute probe also accepts `--probe-coreml-strategy` and
`--probe-fresh-copy`. The latter copies only the selected source graph to a unique
temporary path and removes that copy after the probe; it does not invalidate
existing model caches or replace application models.

Raw results, invocation manifests, fixtures, source candidates and logs are
retained on aiscratch under
`sttcoreai-work/experiments/watch-preparation-2026-10-06`. One interrupted
fastPrediction attempt overlapped another run's post-timing plan query and is
excluded; the reported serial fastPrediction result is the uncontended rerun.


## Watch strategy qualification

Apple Watch Ultra 4, watchOS 27.0.1, signed Release benchmark. Each strategy
has one warmup and three uninterrupted foreground runs of the 20-second
**“We choose to go to the Moon”** clip. All timed runs begin and end at thermal
state 0. Processing includes WAV reads, frontend, encoder, decoder/state updates
and output delivery. It excludes preparation and result serialization.

| Model | fastPrediction prep | Default prep | fastPrediction RTFx | Default RTFx |
| --- | ---: | ---: | ---: | ---: |
| Nemotron English, 1.12 s | 67.55 s | 56.35 s | 7.91× | 8.23× |
| Nemotron 3 Diarization, fast32 | 83.05 s | 63.41 s | 27.05× | 27.28× |
| Parakeet V2, fixed 15 s | 190.79 s | 70.15 s | 26.36× | 27.23× |

All three meet the requested runtime limits. Small warm-speed differences are
within the range of short-run variance; they do not establish that default is
faster. Default reduces the observed preparation time substantially for V2.
ASR token IDs/frame indices, diarization probability hashes, and final TDT
segment token IDs/boundaries agree exactly between strategies. The first ASR
trial contains a suspended pass and is excluded; the repeated default trial
above has three clean passes. Preparation results are observed first loads of
each strategy in this benchmark, with existing caches preserved, rather than
guaranteed globally cold specialization measurements.

Separate Instruments-owned launches validate executed ANE placement for the
first ASR encoder stage, the complete diarization encoder/head, and the first
V2 encoder stage under default. Each control validates all 20 predictions
numerically and has 20 corresponding `AneInference Prediction` hardware
intervals. These sampled stages do not prove placement of every operation in
the full pipelines. Symbolication reports overlapping dylib addresses; raw
hardware event labels/counts and numerical controls remain available.

The trace driver now resolves CoreDevice identifiers to hardware UDIDs before
calling Instruments. Instruments does not accept the CoreDevice service UUID.

Evidence: `strategy-summary.json`, `default-placement-summary.json` and the
per-run directories in `/Volumes/aiscratch/sttcoreai-work/experiments/watch-preparation-2026-10-06`.
The retained Watch bundles now declare default in runtime.json and carry
updated loading.json estimates. Publication remains pending.


## Initial download preparation and cache reuse

A Watch preparation-only control loads the complete default-strategy live ASR
bundle, releases every MLModel handle, then prepares the same graph paths again.
The first preparation takes 54.55 seconds; the second takes 1.01 seconds.
This confirms reuse after releasing handles within the same process. It does
not establish persistence across OS updates, application replacements, cache
eviction, or process restarts. Initial download preparation can therefore finish
without retaining all speech-model weights.

The Watch app queues preparation as each model installation completes, runs one
model at a time while active and idle, shows progress/ETA, and cancels queued
model work before recording/final processing. Capture does not wait for an
in-progress uninterruptible compiler load; speech work waits for its cleanup.
Model-free tests include that priority case. Interrupted preparation resumes
later. Per-bundle fingerprints track successful initial preparation without
modifying notes. No extra transcription or title-generation warmup is run.
