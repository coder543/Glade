# STTCoreAI and FluidAudio performance comparison

STTCoreAI's measured advantages come from specialized model graphs, decoder
batching and reuse, and differences in long-recording processing policy.
Their relative importance depends on the model. Parakeet V2's large default
pipeline gap mostly reflects additional boundary-quality work in FluidAudio;
Nemotron's streaming and diarization advantages have different explanations.
Core AI or Core ML alone does not establish which implementation is faster.

The October 7, 2026 measurements below use an M3 MacBook Air with 16 GB of
memory, macOS 27.0.1, and JFK's **“We choose to go to the Moon”** speech:
1,095.32 seconds of mono 16 kHz audio. The [machine-readable report](comparison-2026-10-07.json)
records individual times, model revisions, asset manifests, profiling and
placement checks. September measurements are labeled separately.

## Parakeet V2 boundary processing and matched cuts

Three Release runs follow one warmup. Loading and specialization are excluded.
The controlled runs use the same 74 contiguous cuts, at most 15 seconds each,
and fresh predictor state per cut. Both retain all 17,525,122 audio samples.

| Configuration | Median time | RTFx | Word errors | WER |
| --- | ---: | ---: | ---: | ---: |
| STTCoreAI Fast, Core AI | 1.89 s | 579× | 79 | 3.56% |
| FluidAudio, identical fixed cuts, four workers | 2.11 s | 518× | 79 | 3.56% |
| FluidAudio file API, overlap retained, seam repairs disabled | 2.44 s | 448× | 56 | 2.52% |
| FluidAudio default file API | 4.10 s | 267× | 47 | 2.12% |
| STTCoreAI Watch-oriented Core ML V2 export on Mac | 4.22 s | 260× | 77 | 3.47% |

WER uses Transformers' Whisper English normalizer with an empty spelling
mapping and word-level Levenshtein distance over 2,220 reference words. Equal
WER does not imply identical errors. One recording does not establish a general
accuracy ranking.

The controlled fixed-cut timings include the CPU frontend, all inference,
decoding and text construction, with PCM loaded before timing. FluidAudio's
file API additionally includes file reading, overlap, merging and repair.
The Core ML recording API includes bounded file reading, chunking and native
word timing construction. Only the fixed-cut comparison directly matches
those timing boundaries. Core AI and FluidAudio recorded nominal thermal
state; the Core ML CLI did not record thermals in this first control.

FluidAudio repairs selected seams after merging overlapping transcripts.
Turning off only its public `seamGapRepair` option saves 1.65 seconds while
increasing word errors from 47 to 56. This removes about 75% of the elapsed
gap between FluidAudio's default pipeline and STTCoreAI Fast. Overlap and
merging account for additional work; the overlap-to-fixed comparison also
changes file-reading scope.

With identical cuts, STTCoreAI delivers about 12% higher throughput, or 10.6%
less elapsed time. FluidAudio's default policy delivers better accuracy on
this speech. STTCoreAI's separately qualified four-minute V2 Quality policy
took 6.26 seconds and produced 45 word errors in September; it is a different
context/quality choice, not the same workload as either short-window pipeline.
[Quality qualification](../Parakeet/v2-quality-release-2026-09-27.json).

## Graph authoring and decoder scheduling

STTCoreAI reauthors Conformer computation for ANE execution using channels-first
tensors, pointwise convolution projections, per-head attention and an exact
Fourier representation of relative-position attention. The representation
retains every learned relative offset and the complete attention context.
FP16 and quantization still introduce numerical differences.

Earlier same-policy Core AI optimization reduced the full pass from 3.157 to
1.898 seconds through the Fourier formulation, decoder batch size and buffer
reuse. The initial Core AI implementation was slower than FluidAudio's matched
reference. This supports model-specific authoring and scheduling as causes
of improvement rather than a universal advantage of Core AI.
[Optimization evidence](../Parakeet/verification-2026-09-26.json).
Apple's [ANE Transformer guidance](https://machinelearning.apple.com/research/neural-engine-transformers)
also documents the importance of layout and weight reuse.

The fixed-cut FluidAudio profile records 4,493 predictor and 5,661 joint
synchronous Core ML calls. Its decoder models run on CPU in the inspected
compute plan, while four independent workers overlap recording processing.
STTCoreAI Fast uses a 128-lane ANE decoder for the 74 independent utterances,
with separate recurrent states, precomputed embedding projections and reusable
strided buffers. FluidAudio already uses concurrency and output backings;
the granularity and organization of the work differ. Concurrent profiling
duration sums cannot be subtracted from wall-clock time.

## Nemotron streaming and diarization

The September streaming measurements use each model's 1.12-second tier,
persistent state, preloaded audio and no real-time sleeps. They include
frontend work, greedy decoding, partial transcript retrieval and final flush.

| Model and comparison date | STTCoreAI | FluidAudio | Throughput ratio |
| --- | ---: | ---: | ---: |
| English streaming, September 27 | 14.68 s / 74.6× | 22.48 s / 48.7× | 1.53× |
| Multilingual streaming, September 27 | 17.10 s / 64.1× | 25.26 s / 43.4× | 1.48× |
| Diarization fast128, October 7, FluidAudio CPU+ANE | 2.00 s / 548× | 3.06 s / 358× | 1.53× |
| Diarization fast32, October 7, FluidAudio prediction profiling enabled | 5.08 s / 216× | 6.14 s / 178× | 1.21× |

These streaming comparisons do not use Parakeet's seam-repair pipeline.
STTCoreAI caches the unchanged RNNT predictor output while advancing across
blank frames and evaluates joint decisions across multiple frames. A nonblank
invalidates subsequent speculative decisions before decoding continues.
The inspected FluidAudio English pipeline invokes predictor/joint computation
inside each frame/symbol loop. That code difference and STTCoreAI's buffer/cache
experiments support an execution-efficiency explanation. They do not isolate
every contribution to the cross-runtime difference.

The multilingual comparison has a material configuration difference:
STTCoreAI preserves 56 semantic history positions, while the inspected
FluidAudio metadata specifies 42. The current English dual-preview mode also
performs additional 160 ms encoder updates. Its throughput must be compared
with another dual-preview implementation, not with the single-tier times above.
[Streaming methods and source qualification](../Nemotron/README.md).

The October diarization control uses current FluidAudio at
`ea63ac36fcadb8a6611d0f58a8e4a0e7dd4381e2`, including its newer
`monolithic/v2` FP16-I/O, gather-free exports. The earlier exports had M3
compilation problems. [Upstream correction](https://github.com/FluidInference/FluidAudio/pull/960).
The two implementations retain the same speaker-cache, FIFO and context
policies; STTCoreAI's physical encoder capacity is slightly larger.

FluidAudio fast128 takes 3.36 seconds with `.all`, or 3.06 seconds with
CPU+ANE. Separate 60-second-prefix captures include all 12 warmup/measured
prediction scopes: every prediction has ANE activity, and CPU+ANE has zero
target-process GPU intervals. Most of the remaining gap occurs inside model
predictions. Layout and compiler behavior are plausible contributors, but the
graph, compiler and runtime contributions are not individually isolated.

The models' probabilities differ. On common frames, threshold decisions differ
over 0.59% of the union of active speaker/frame decisions for fast128 and 2.36%
for fast32. FluidAudio also emits two additional tail frames. These are agreement
checks on a largely single-speaker recording, not human-annotated diarization
error rates or evidence of equivalent multi-speaker accuracy.

## Core ML decoder opportunity for Apple Watch

The Core ML TDT runtime encodes a bounded batch but calls the scalar CPU decoder
once per chunk. Its CPU matrices therefore process one recurrent state at a
time, whereas the fastest Core AI configuration reuses weights across many
independent states on the ANE. The 1.81-second Mac decoder scope includes native
transcript/timing construction as well as inference.

The earlier Watch Ultra full-speech control spends 16.66–19.38 seconds in that
decoder scope out of 42.70–45.23 seconds overall. The older V2 short-recording
control spends 0.21–0.24 seconds there out of approximately 0.79 seconds.
The Mac stage fraction is therefore not the only reason to investigate this.
[Watch Ultra evidence](../WatchCoreML/parakeet-ultra-2026-10-06.md).

An existing batched CPU decoder uses matrix-matrix operations across independent
utterances. Applying it to the already encoded eight-chunk batch needs no weight
export or new specialization. Production defaults remain scalar while the candidate
is qualified. A Core ML ANE decoder is a separate
candidate with additional compilation, memory and numerical considerations.
Mac gains must be checked on Watch before selecting its shipping policy.

The October 7 Mac experiment uses Ultra's unchanged Core ML graphs, native VAD,
39 contiguous chunks, eight-chunk recording batches, one encoder prediction at
a time and default specialization. Every fresh Release process runs one full
warmup and three timed full recordings.

| CPU decoder policy | Full pass | RTFx | Decoder scope |
| --- | ---: | ---: | ---: |
| Scalar, repeat control | 6.51 s | 168× | 3.19 s |
| Batched, default BLAS threading | 5.51 s | 199× | 2.22 s |
| Batched, single-threaded BLAS | 5.38 s | 204× | 2.09 s |

The best candidate delivers 21% higher throughput and 17% less elapsed time
than the repeat control. All measured runs exactly match the same text, token
IDs, native token/word timings, cuts and complete sample coverage. Single-thread
selection uses Accelerate's public `BLASSetThreading` only within synchronous
decoder work, restoring the prior thread-local setting before returning.

Both the batched candidates and the cached scalar repeat peak at approximately
1.48–1.49 GB of sampled attributed memory, with an unchanged 1.073 GB neural
ledger. The initial scalar process peaked at 1.36 GB, but that lower number was
not reproduced by the scalar repeat; it does not establish a batching penalty.
The initial control's last run ended at fair thermal state; the batched candidates
and reverse scalar control were nominal throughout. Watch performance and memory
for these candidates remain separate qualification work.
[Individual runs and reproduction](coreml-decoder-2026-10-07.json).

## Phonon-2: speed, context policy and compressed size

The October 7 control uses current FluidAudio at the same `ea63ac36…` revision
as the diarization comparison, its recommended sparse/eight-row encoder, and
the unchanged published STTCoreAI LUT6 bundle. Each configuration has three
Release measurements after warmup. The complete speech lasts 1,095.32 seconds.
[Detailed results and asset hashes](../Phonon/fluid-comparison-2026-10-07.json).
[Public reference harness](../Phonon/FluidAudioReference/README.md).

| Configuration | 20-second clip | Full speech | Full RTFx | Full WER | Attributed full-pass memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| STTCoreAI published LUT6, native pause cuts | 265 ms | 2.51 s | 437× | 2.93% | 1.09 GB |
| FluidAudio default file API | 131 ms | 4.48 s | 245× | 3.06% | 0.44 GB |
| FluidAudio file API, seam repairs disabled | — | 2.71 s | 404× | 5.14% | See JSON |
| STTCoreAI LUT6, forced fixed 15-second cuts | — | 4.74 s | 231× | 9.28% | See JSON |
| FluidAudio, identical fixed cuts, four workers | — | 2.25 s | 487× | 9.46% | See JSON |
| Fermion/MLX publisher CLI, September 30 | — | 12.54 s | 87× | 3.02%¹ | 11.34 GB¹ |

¹ Publisher WER and memory come from the retained same-runtime API controls;
the CLI supplies the 12.54-second time. Its API memory control took 12.59 seconds
at the median. That large figure includes the MLX reusable cache, rather than
only active tensors. The publisher was not rerun for this audit.

The native STTCoreAI policy retains every sample in 37 pause-aligned chunks of
25–35 seconds. Its encoder has a 448-position, approximately 35.8-second shape.
FluidAudio uses a 15-second shape with overlap, silence-aligned boundaries,
merging, silent-tail handling and optional seam redecoding. The native full-file
results therefore compare useful application behaviors, not identical graphs
or chunk contexts. FluidAudio's file timer also includes I/O, while STTCoreAI
reports file reading/planning separately. All timed runs were thermally nominal.

The memory figures describe these harnesses, including their retained buffers
and model caches. STTCoreAI preloads PCM, retains CPU decoder weights and runs
a scalar GPU reference warmup before measurement; FluidAudio's file API reads
bounded windows. They are not isolated graph-residency or shipping-app peaks.

Disabling seam repairs saves 1.77 seconds, accounting for about 90% of the
elapsed default-pipeline gap, while increasing errors from 68 to 114. STTCoreAI's
native cuts produce 65 errors. That small 65-versus-68 difference does not
establish a general accuracy advantage. FluidAudio's 15-second shape wins the
short clip by roughly twofold; both short transcripts normalize identically.

The fixed-cut control covers the same 74 cuts and all 17,525,122 samples, with
preloaded PCM. It exposes the cost of misusing the existing larger export:
STTCoreAI pads every 15-second cut to 448 positions and performs twice as many
encoder passes as its native policy. FluidAudio is roughly twice as fast in
this control. Both lose substantial accuracy at the fixed boundaries. One
STTCoreAI batched chunk differs from its scalar reference due to decoder
rounding; repeatability and the resulting WER are recorded rather than hidden.
The native-cut batch matches its scalar reference exactly.

FluidAudio's separate no-repair profile counts 4,768 predictor and 8,501 joint
calls. Its public Core ML compute plan places those small models on CPU and
the encoder's dense computation on ANE. The short capture records four outer
encoder ANE prediction intervals and no target GPU intervals. The Core AI
full-recording capture separates the GPU scalar reference warmup from the timed
batch: the latter has 259 encoder/subsampling calls, 234 decoder calls, 493 ANE
predictions and zero target GPU intervals. These establish execution, not ALU
occupancy. Headline results use untraced, unprofiled measurements.

A follow-up short-clip profile identifies the decoder as the larger penalty:
the profiled median is 281 ms, including 70 ms of encoder pipeline work and
211 ms of decoding. The 20-second clip is one utterance, so the graph decoder
selects its smallest 16-lane function with one active lane. By comparison, the
long file fills 37 lanes of its 64-lane function. Both retain independent state
per utterance.

The short decoder is actually on ANE: all 138 calls have an ANE prediction,
and the timed pass has zero target GPU intervals. Their hardware intervals
sum to 49 ms within a 166 ms traced decoder span. The remaining time is outside
those hardware intervals, including runtime, transfer and host work; it cannot
all be labeled dispatch latency. This is poor amortization for one utterance,
alongside the encoder's 35.8-second padding. The existing CPU decoder control
reduces the complete clip to 172 ms with identical tokens and text, keeping the
same encoder shape. That supports single-utterance decoder scheduling as an
optimization opportunity rather than treating additional encoder shapes as
the whole answer. Profiling and tracing are separate from headline timings.
[Short decoder evidence](../Phonon/short-decoder-2026-10-07.json).

| Bundle | Published download | Extracted files | Local lossless LZRAVEN archive |
| --- | ---: | ---: | ---: |
| FluidAudio recommended sparse/eight-row bundle | 357.6 MB | 357.6 MB | 210.6 MB |
| STTCoreAI LUT6 | 283.2 MB archive | 583.4 MB | 283.2 MB |
| STTCoreAI LUT4 | 235.0 MB archive | 438.6 MB | 235.0 MB |
| STTCoreAI size-focused | 178.6 MB archive | 217.2 MB | 178.6 MB |
| Original Fermion checkpoint | 163.5 MB compressed | 177.4 MB container | — |

Sizes use decimal MB. FluidAudio's required payload is 357,573,278 bytes;
including notices, README and configuration adds about 30 KB. Its 210.6 MB
archive is a local packaging experiment, not a published upstream artifact.
It uses the same LZRAVEN codec and 4 MiB blocks as our published archives;
every extracted file was verified byte-for-byte. LZFSE instead produces
256.8 MB. Comparing FluidAudio's ordinary files with our compressed archive
alone would conflate graph representation and delivery compression.

FluidAudio combines a sparsity mask with palettes for the nonzero weights;
STTCoreAI LUT6 uses dense palettes. Both preserve the upstream five-value
encoder weights, with FP16 execution. Their smaller 176 MB encoder brings
the complete required bundle to 212.7 MB, but is a different speed/size choice
that was not benchmarked here. Upstream reports it substantially slower on ANE.
[FluidAudio model card](https://huggingface.co/FluidInference/phonon-2-coreml).

The fastest Core AI configuration trades more extracted storage and attributed
memory for the native full-file result. Its first observed encoder preparation
took 66.2 seconds; FluidAudio's first observed complete load took 65.4 seconds.
These are not controlled cold-cache comparisons. The other two Core AI variants'
performance remains in the separately labeled September qualification reports.
No weights, application defaults or FluidAudio implementation were changed.

## Scope of the broader comparison

FluidAudio also supports Parakeet V3, Ultra, TDT/CTC 110M, Phonon-2 and Cohere.
[Current model catalog](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/Models.md).
The Parakeet V2 repair ablation does not establish the cause or magnitude of
differences for all of these models. Controlled current-FluidAudio comparisons
for the remaining implementations remain separate measurements. Existing Cohere
numbers compare against transcribe.cpp. The Phonon comparisons above distinguish
current FluidAudio from the retained Fermion/MLX publisher baseline.

The V2 Fast download is about 701 MB versus 464 MB for FluidAudio's required V2
components. Quantization, graph variants and retained CPU decoder weights
contribute to the size difference. FluidAudio supports older operating systems
and a broader set of runtime options. These results establish neither a general
accuracy ranking nor an energy advantage, and Mac ratios do not predict iPhone
or Watch ratios. Individual developer skill and priorities cannot be inferred
from these measurements.
