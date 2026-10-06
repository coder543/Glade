# Parakeet Ultra Core ML qualification

Experimental conversion of `moondream/parakeet-ultra`, revision
`73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`. It preserves the checkpoint's
native subsampling/VAD head and pause-based, up-to-30-second chunk policy.
All audio, including silence, is retained. Six four-layer encoder stages use
W8A16 compression, full relative attention and a 384-position input shape.
The host frontend and TDT decoder run on CPU. Runtime metadata requests
Core ML CPU+ANE with the default specialization strategy and resident models.

Portable graphs occupy 662.87 MB; the CPU decoder occupies 126.23 MB.
The VAD graph is 4.79 MB and includes its own copy of the subsampler.
This candidate is not published or selected by LexemeWatch.

## Numerical checks

Authoring validation agrees with the independent FP32 checkpoint reference:
encoder relative RMS 2.17e-6, exact token IDs/frames/durations, and maximum
VAD probability error 1.19e-7. These checks validate conversion mathematics
before native execution, rather than accelerator arithmetic.

On the M3 Mac, native CPU+ANE replay of the 20-second
**“We choose to go to the Moon”** clip produces the same token IDs as FP32.
Encoder relative RMS is 0.02496. One of 75 token frame indices differs by
80 ms; one duration also differs. The other frame indices agree.

Across the complete 1,095.32-second speech, native VAD probabilities have
23 threshold disagreements out of 13,692 frames. None changes a cut:
the resulting 39 chunk boundaries match both the FP32 speech-head control
and the previously qualified Core AI bundle. The Swift recording pipeline
independently produces that same plan and verifies contiguous coverage of
all 17,525,122 samples.

The three native Swift runs have identical token IDs. They match the FP32
token IDs in 36 of 39 segments; the remaining differences are punctuation
and capitalization. After lowercasing and removing punctuation, the complete
native and FP32 transcripts agree. Both have 82 word errors over the
2,201-word reference (3.73% WER) under that normalization. This is one
public recording, not a general accuracy benchmark.

## Mac recording pipeline

M3 MacBook Air, macOS 27.0.1, signed Release harness. One 20-second warmup
precedes three full-speech runs. Timings include bounded WAV reading,
native VAD, chunking, frontend, predictions, CPU decoding and ordered delivery;
they exclude initial preparation and report serialization.

| Observation | Value |
| --- | ---: |
| Observed initial preparation | 99.73 s |
| Full-speech run times | 7.05 / 6.98 / 7.27 s |
| Median full-speech RTFx | 155.27× |
| First warmup, 20 seconds | 0.341 s / 58.61× |
| Sampled peak attributed memory across full runs | 3.11 GB |

The short measurement is the first warmup, not a warmed three-run median.
In the median full run, encoder stages total approximately 3.09 seconds,
CPU decoding 3.16 seconds, subsampling 0.18 seconds and VAD predictions
0.18 seconds. VAD frontend and scheduling also contribute to end-to-end time.

Memory samples occur every 50 ms and include client physical footprint plus
the separate neural non-footprint ledger. They exclude clean mapped pages
and unattributed system memory. They are not total system residency.
Watch qualification below measures the larger graphs independently rather
than using Mac memory as a Watch prediction.

## Watch recording pipeline

Apple Watch Ultra 4, watchOS 27.0.1, signed Release benchmark. The candidate
is stored in a separate benchmark directory. Existing application models
and notes are preserved. Default specialization, one encoder prediction at
a time, and the bundle's eight-chunk recording batch are used throughout.
Each input has one warmup followed by three uninterrupted foreground runs;
thermal state is 0 at the beginning and end of every timed run.

| Input | Run times | Median RTFx |
| --- | --- | ---: |
| 20-second Moon-speech excerpt | 0.984 / 1.089 / 0.962 s | 20.32× |
| Complete 1,095.32-second Moon speech | 45.23 / 42.71 / 42.70 s | 25.64× |

Observed initial preparation takes 85.42 seconds. A new benchmark process
loads the same models in 2.30 seconds, demonstrating cache reuse across those
two launches with the same application and source paths. This does not
guarantee cache persistence after an OS update, app replacement or eviction.

Every full run retains all audio, uses the same 39 FP32 cut boundaries and
produces a normalized transcript identical to FP32. Native token IDs are
stable across full runs. Some punctuation/capitalization differs from Mac;
the matching normalized transcript yields the same 3.73% WER.
Peak sampled full-run client footprint is 206.98 MB, neural attribution
1,073.77 MB and their combined peak 1,280.76 MB. Minimum measured app
headroom is 107.59 MB. These ledgers do not establish physical residency
of every model page or total-system memory use.

The default-strategy V2 candidate's earlier 20-second median is 27.23×;
Ultra's 20.32× is slower on that input. V2 uses fixed 15-second cuts,
whereas Ultra uses up-to-30-second native VAD cuts and a larger vocabulary.
No matching full-speech Watch V2 measurement was taken here, so the short
comparison must not be presented as a long-recording speed ratio. V2 remains
the selected Watch final model; Ultra is a qualified experimental candidate.

## Complete Watch placement capture

An Instruments-owned launch records a separate complete timed full-speech
pass. Recording-start synchronization completes in 3.64 seconds. The trace
ends with “Target app exited” and exit status 0; it does not disconnect.
The traced output matches the untraced Watch run's tokens, boundaries and
text. The traced timing is diagnostic and excluded from the table above.

All 39 subsampling calls and all 39 calls to each of the six encoder stages
enclose a corresponding hardware ANE prediction. The trace also contains
46 VAD predictions, matching the recorded VAD call count. There are 319
ANE predictions within the timed recording and zero app GPU intervals.
The host frontend, chunk planning and TDT decoding remain CPU work. Hardware
intervals establish execution, not ALU utilization or memory bandwidth.

The initial analysis omitted the Core ML `Parakeet TDT encoder` signpost name.
The parser now recognizes it, and the benchmark driver validates Core ML
TDT stage counts. Replaying the saved complete capture verifies all counts;
no additional device run was needed. Instruments also reports overlapping
system dylib addresses during symbolication. Raw event labels and the
complete application/recording scopes remain available.

Evidence is retained at
`/Volumes/aiscratch/sttcoreai-work/experiments/watch-ultra-coreml-2026-10-06`:
`native-20s.json`, `full-vad-source.json`,
`vad-chunk-plan-comparison.json`, `mac-full.json`, and
`mac-qualification-summary.json`, plus `watch-20s/`, `watch-full/`,
`watch-qualification-summary.json`, and
`watch-full-placement/analysis-validation.json`.
