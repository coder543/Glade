# Granite Core AI measurements

Measurements in progress, 2026-09-25. Hardware: MacBook Air M3, 16 GB;
macOS 27.0 (26A428), Xcode 27.0 (27A266a). These results do not establish
performance on other chips or an optimal implementation.

## Full JFK recording

The supplied `jfk_rice_16k.wav` contains **1,095.320125 seconds (18:15.32)**,
mono 16 kHz PCM. SHA256:
`4c75c2e9e8beaf7140f5d6dc496f36def3d1084a10f7b363482d0bcbc675ce2b`.
iPhone inference testing is deferred.

The best FP16 result among the tested pause policies transcribes the complete
file in **49.488 s**; W8A16 with the same boundaries takes **45.072 s** but has
more word differences. These are experimental segmented runs. A single editor
context over the entire recording fails quality in both the ANE and source-editor
checks below. Lexeme now uses the library’s bounded 60-second policy; those newer results are reported separately below.

### A single full context fails quality

The native FP16 tiled runtime completed the entire recording in **126.311 s**,
with 16,142 combined audio/edit positions and a peak client physical footprint
of **4.163 GB**. All layers remained finite, but the final transcript collapsed
to repeated fragments. **This is a failed transcription, not a usable speed result.**

IBM's original FP32 editor layers on MPS also collapse on the same supplied
acoustic/draft embeddings. That diagnostic computes every query against all keys
in one softmax, splitting query rows only to bound allocation. It is independent
of the Core AI attention-tile merge and FP16 range transformations. It is an
editor-only quality check, not a stock end-to-end baseline measurement.

This strongly implicates out-of-range context: the checkpoint config specifies
4,096 positions, and the [NLE paper](https://arxiv.org/html/2603.08397v1) describes
maximum training audio of 80 seconds, increased to 120 seconds for NLE++.
The experiment does not establish a precise quality cutoff for this checkpoint.
Changing runtime shapes or avoiding quadratic allocation does not extend the
model's learned context capability.

### Experimental pause-based processing

A separate experiment divides the complete file at the lowest-energy 400-ms
window between 90 and 120 seconds after the previous cut. It produces 11 sections,
including the final 34.28 seconds. No audio samples are discarded or overlapped.
Each section receives its own full bidirectional editor context. All lengths use
the **same weight bundle**, with reusable computation tiles: 4.6 GiB for FP16,
or 2.508 GiB for W8A16. There is no separate weight download per input length.

| Measurement | FP16 | W8A16 |
| --- | ---: | ---: |
| Complete-file runs | 51.151, 50.056, 49.624 s | 46.481, 46.721, 46.951 s |
| Median | **50.056 s** | **46.721 s** |
| Audio duration / median time | **21.88×** | **23.44×** |
| Peak client physical footprint | **4.060 GB** | **2.891 GB** |
| Cached model load, excluded from transcription | 9.790 s | 10.812 s |

There is one 20-second warmup, then three complete-file runs for each precision.
FP16's warmup exactly matches the short FP32 reference. W8A16's does not: it
changes the opening name and drops one “and.” The initial exact-match gate
stopped the W8A16 benchmark; the difference was retained and reviewed before
running the measurements without that gate. No W8A16 reference match is claimed.
Timing includes native feature extraction, all graphs, host attention merging,
decoding, and joining section text; WAV decoding, precomputed pause selection,
and model loading are excluded. Each precision produced identical transcripts
across its three runs. Thermal state remained nominal.
Initial FP16 specialization took 284.98 seconds in the earlier whole-context run;
cached loading and first compilation must not be conflated.

In the median 90–120-second FP16 run, encoder processing took 18.38 s,
projector 2.96 s, editor 25.43 s, vocabulary heads 2.79 s, and features 0.44 s.
Within the editor,
attention calls/readback took 8.30 s, host FP32 softmax merging 4.66 s,
Q/K/V projections 3.48 s, and output/MLP stages 7.73 s. These measurements
identify remaining host and dispatch overhead; they do not establish an optimal
implementation or energy efficiency.

The transcript is coherent across the entire speech. It differs from Rice's
[published speech](https://www.rice.edu/kennedy) by 56 normalized word edits over
2,219 reference words (2.52%). **This is not a validated WER:** the published text
omits spoken repetitions and differs in word/number formatting. There are also
real recognition errors, including names. A difficult 119.54-second rocket
section replayed through the FP32 source editor retains most of the same errors,
with a few additional FP16-dependent word differences.

W8A16 differs by **99 normalized word edits (4.46%)** against the same published
text, including additional omissions and substitutions. Its 6.7% latency reduction
and 28.8% client-memory reduction come with a visible quality cost in this export.
FP16 is the stronger quality result here. Neither percentage is validated WER,
and this single recording does not establish that the segmentation policy
preserves accuracy generally.
The policy remains a benchmark experiment, separate from Lexeme's validated
fixed/multiple-capacity runtime. The app now rejects bundles that claim editor
capacities beyond the pinned checkpoint's configured 4,096 positions and
preflights audio against both encoder and minimum editor capacity. It does not
silently split long recordings or extend the checkpoint's context.

An additional comparison searches for pauses between **60 and 80 seconds**,
giving 16 contiguous sections. It uses the same respective bundles, and no audio
is discarded. Results:

| Measurement | FP16 | W8A16 |
| --- | ---: | ---: |
| Complete-file runs | 49.597, 49.488, 49.119 s | 45.088, 45.003, 45.072 s |
| Median | **49.488 s** | **45.072 s** |
| Audio duration / median time | **22.13×** | **24.30×** |
| Peak client physical footprint | **3.957 GB** | **2.755 GB** |
| Cached model load, excluded from transcription | 11.393 s | 13.802 s |
| Word distance from published text | **48 / 2,219 (2.16%)** | **84 / 2,219 (3.79%)** |

Each precision produces identical transcripts across its three runs, with
nominal thermal state and no cache rebuilds. Both have fewer word differences
than with the longer sections. This does not establish a universally better
segmentation policy or a validated WER. W8A16 is 8.9% faster and has 30.4% less
client footprint than FP16 here, but its additional errors still favor FP16 for
quality. Artifacts:
`swift-tiled-{fp16,w8a16}-segmented-80s-jfk.json`,
`length-evaluation/jfk-pause-segments-80s.json`, and
`length-evaluation/jfk-ane-{fp16,w8a16}-80s-transcript.txt`.

### Placement and memory diagnosis

A native trace of the reusable FP16 tile graphs contains **148 runtime calls**,
all containing ANE execution, and **164 ANE predictions**. All **48 target GPU
intervals** occur within the 16 encoder calls; the projector, vocabulary heads,
editor projections, editor MLPs, and tiled attention show no target GPU intervals.
ANE prediction intervals sum to 824.0 ms and GPU intervals to 57.6 ms in this
short trace. Runtime signposts establish stage attribution even when Core AI's
own profiling metadata is redacted. This is heavy ANE use, **not ANE-only execution**.
Long recordings repeat the same fixed tile functions; this short trace is not a
complete long-recording utilization or power trace.

The corresponding W8A16 tile trace contains **164 runtime calls and 164 ANE
predictions**, with **zero target GPU intervals**. ANE predictions sum to
855.9 ms in that traced short run. Feature extraction, attention-statistic
merging, and token handling still use the CPU. These are actual execution
observations, not just a requested compute preference.

The initial W8A16 tiled export did fall back to GPU: the beta compiler rejected
2,400-frame encoder tiles and editor assets with both projection and MLP entry
points. The measured export uses 1,200-frame encoder tiles and separate assets
for the editor's disjoint projection/MLP weights; neither duplicates the weights
per sequence length. This compiles without those errors and has the traced
placement above. FP16 uses 2,400-frame encoder tiles; both use 1,024-query and
512-key editor tiles. Thus the two measurements compare their working runtime
configurations, not identical tiling with only a precision flag changed.
The corrected W8A16 bundle's public process cache occupies 2.121 GiB, in addition
to its 2.508 GiB source assets. Private driver caches are outside this audit.

The first Python full-file attempt failed before completion. A minimal repeated
attention probe isolates approximately 4.3 MB/call growth in the beta Python
runtime path, including with no readback, explicit garbage collection, and
autorelease scopes. The native probe stays around 45–50 MB over 401 calls.
Native whole-file tests then complete without exhausting local storage. Reported
physical footprint is sampled every 20 ms and excludes external ANE driver/service
allocations; it is not total system memory.

Raw artifacts: `swift-tiled-fp16-full-jfk.json`,
`swift-tiled-{fp16,w8a16}-segmented-jfk.json`,
`tiled-{fp16,w8a16}-signpost-placement.json`, and
`length-evaluation/` under `/Volumes/aiscratch/lexeme-granite-coreai`.
Readable transcripts are `length-evaluation/jfk-ane-{fp16,w8a16}-transcript.txt`.
Stock transcribe.cpp rejects this full context at its configured context gate;
its frame-level vocabulary allocation would also be impractical here. No valid
single-context end-to-end transcribe.cpp comparison is claimed.

## End-to-end transcription

The identical 20-second JFK WAV is decoded before timing. Each timed interval
includes feature extraction, both networks, host editing, and final text decoding;
model loading is excluded. One warmup, three measured runs, medians below.
All Core AI graphs currently use fixed 1,200-frame/512-editor-position capacities.

| Implementation | Median | Output observation |
| --- | ---: | --- |
| Core AI FP16, ANE | 577.94 ms | Matches staged CPU FP32 reference |
| Core AI W8A16, ANE preference | 458.64 ms | Changes first proper name and drops one “and” |
| Core AI W8A8, ANE | 430.57 ms | **Unusable initial calibration:** repeats “thank” |
| IBM PyTorch MPS, FP16, eager attention | 945.32 ms | Changes first proper name |
| IBM PyTorch MPS, BF16, eager attention | 978.85 ms | Changes first proper name |
| transcribe.cpp Q8_0, Metal | 1,335.00 ms | Matches Core AI FP16 |

Q8_0 is a weight format, not a W8A8 execution guarantee. In the checked-out
Metal implementation, each block stores 32 signed INT8 weights and one FP16
scale (8.5 bits/weight). Granite's graph activations are FP32; its large Q8_0
matrix kernels use dequantized FP16 weight tiles, FP16 activation tiles, and
FP32 accumulators/output. Other operations use floating-point kernels. Label
this **weight-only Q8_0, mixed FP16/FP32 Metal execution**. Its scale per 32
weights differs from our ANE export's per-output-channel quantization, so their
accuracy is not a comparison of identical INT8 weights.

The short fixed-shape W8A16 table entry has not received its own placement trace;
the separate tiled W8A16 runtime is traced above. W8A8 development was stopped after this
result: its small speed gain did not justify further accuracy repair. “W8A8” in these
experiments means INT8 convolution weights and inputs; attention, normalization,
residual operations, embeddings, and graph boundaries remain FP16. Instruments
can verify ANE execution but does not establish every kernel's internal arithmetic
bit width.

The initial W8A8 result is only 6.1% faster than W8A16, not a doubling. Its
transcript failure prevents treating this as a useful speed/accuracy tradeoff.
This does not establish the chip's peak INT8 throughput. Its Instruments trace
has 162/162 calls containing ANE predictions and zero benchmark-process GPU
intervals, so the failure is not explained by the whole model falling back to GPU.

The FP16 Instruments trace contains 162 Core AI function executions and 162
temporally contained ANE predictions, with no GPU intervals from the benchmark
process. That trace predates the posterior-pooling epsilon correction, which
did not change the heavy graph structure; the table uses the corrected export.

## Limited accuracy check

Twelve intact LibriSpeech clips, 108.735 seconds, 253 normalized reference words.
The clips are excluded from quantization calibration. Each has one warmup and one
measured transcription. This small English fixture is a regression check, not a
general ASR quality evaluation.

| Implementation | Word errors | Sum of measured clip times |
| --- | ---: | ---: |
| Core AI FP16 | 3 / 253 | 6.621 s |
| Core AI W8A16 | 6 / 253 | 5.331 s |
| transcribe.cpp Q8_0 | 3 / 253 | 8.039 s |

FP16 and transcribe.cpp transcripts match on all twelve clips. Short clips pay
for the same fixed padding as longer clips in the current Core AI export;
transcribe.cpp scales its shapes with the recording length.

Scoring uses Transformers' Whisper EnglishTextNormalizer with an empty spelling
mapping. It therefore counts British/American spelling differences and reference
word-boundary differences (for example, “Michael Angelo” versus “Michelangelo”).
Retained transcripts allow those differences to be reviewed separately.

## Memory and storage boundaries

`/usr/bin/time -l` reports median per-process peak physical footprint across the
twelve separate runs of 0.562 GB for FP16, 0.562 GB for W8A16, and 3.214 GB for
transcribe.cpp. These are **not total system memory figures**: Core AI's ANE
driver/service allocations are not necessarily charged to the client process.
Cold compilation increases the first Core AI process peak. Device viability
still needs direct measurement on the iPhone.

FP16 source assets occupy about 4.6 GiB; W8A16 about 2.5 GiB. Compiled caches
require additional local disk space and can be invalidated independently of the
source assets. One source asset with multiple input capacities is under test;
download weight sharing and compiled/resident weight sharing are separate checks.

An actual editor-layer probe now supports 512 and 1,024 positions in one
71.44 MB source asset. Its Core AI cache occupies 71.50 MB, including one
71.31 MB weight payload with nine shared constant resources. Both lengths
match the FP32 reference at 80.78 dB PSNR. The native Instruments trace contains
22/22 ANE predictions and no GPU intervals. The cache manifest also marks both
entry points as fully placed on ANE. A directory named `MPSGraph` inside the
cache is not evidence of GPU execution: this framework can wrap ANE execution.

This establishes weight sharing in the source asset and Core AI cache for the
probe. It does not yet measure private driver cache duplication or total resident
memory of the complete model. Full-model shape and memory tests are in progress.

## Reproducibility

- Model-free verification: eight math checks, eight Swift package tests, and
  the four targeted macOS `GraniteSpeechTests` pass. The broader six-suite,
  54-test app check passed earlier in the work. No iPhone inference or desktop
  UI automation was run for this full-file experiment.
- Successful native traces are archived with verified SHA256 hashes in
  `native-traces/` on the scratch share. Obsolete Python tiled caches (4.514 GB),
  failed W8A16 native caches (1.819 GiB), and the failed intermediate W8 bundle
  were removed. Approximately 28.9 GiB remains free locally after cleanup;
  the successful bundles, checkpoint, and user-supplied audio are retained.
- IBM checkpoint: `a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2`.
- transcribe.cpp: `c83df3f229accd6f769cb91b638cd365f3624c9c`, Metal, four CPU threads.
- GGUF repository: `handy-computer/granite-speech-4.1-2b-nar-gguf`, revision
  `c186f8d7ed6c67b947b90fd8ed9587be971766fa`.
- Evaluation dataset: `hf-internal-testing/librispeech_asr_dummy`, revision
  `5be91486e11a2d616f4ec5db8d3fd248585ac07a`; selection and audio hashes are
  recorded in `evaluation-audio/manifest.json`.
- Calibration: three separate 12-second JFK excerpts starting at 60, 180, and
  420 seconds, with hashes in `calibration-audio/manifest.json`.
- Raw outputs, timings, export assets, and reference tensors are under
  `/Volumes/aiscratch/lexeme-granite-coreai`; none are committed model files.

Apple's [quantization guidance](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-perf.html)
identifies increased INT8×INT8 throughput on A17 Pro and M4. It does not establish
that M3 has the same INT8 throughput. Measure the Mac and iPhone separately.
