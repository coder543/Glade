# Parakeet TDT V2 experiments

The [V2/V3 quality chunking comparison](SILERO_CHUNKING.md) measures fixed
four-minute cuts against Silero-guided five- and thirty-second search windows.
The [six-recording follow-up](SILERO_GENERALIZATION.md) supports retaining fixed
cuts for both models; these are internal policy checks, not published HF WERs.

This implementation starts from NVIDIA's NeMo checkpoint, not from FluidAudio's
code or converted models. FluidAudio is only invoked through its public API as
a timing/accuracy reference. Phone measurements are deferred.

The separate [five-minute full-context experiment](LONG_CONTEXT.md) and
[AoT investigation](../AOT.md) retain the short bundle below as a control.

Final verification: **1.898 seconds median** for JFK with the finite Fourier
relative-attention basis and batched decoder, consistent with the earlier
1.889-second measurement. The earlier original-runtime control took 3.157
seconds; the previously measured FluidAudio public-API reference took 2.068
seconds. The requested 1.7-second target remains unmet, and optimization has
stopped at the user's request.

The five verification runs took **1.863, 1.898, 1.852, 1.904 and 1.971 seconds**
(577x real time at the median). Every chunk's token IDs match the previous
validated Fourier result in every run. Thermal state was nominal throughout.
The release build and all 35 model-free unit tests passed. Cached preparation
took 0.329 seconds and is excluded, along with file decoding, chunk planning
and warmup. The CPU frontend and every inference stage are included. See
[`verification-2026-09-26.json`](verification-2026-09-26.json) for individual
times, numerical validation scope, memory caveats and the reproduction command.

The measured configuration uses the scalar Fourier encoder, W8A16, four
concurrent encoder calls, and a 128-lane ANE decoder with reusable output
buffers and cached FP16 features. Reproduce it explicitly:

```sh
python Models/Parakeet/export.py --checkpoint SOURCE_CHECKPOINT \
  --audio JFK_20S_WAV --output BUNDLE --frames 192 --relative-attention fourier
python Models/Parakeet/export_decoder.py --checkpoint SOURCE_CHECKPOINT \
  --output BUNDLE/decoder.aimodel
python Models/Parakeet/export_decoder.py --checkpoint SOURCE_CHECKPOINT \
  --output BUNDLE/decoder_batch.aimodel --batched --batches 16 32 64 128
swift build -c release --product parakeet-coreai-bench -j 2
.build/release/parakeet-coreai-bench --model BUNDLE --audio JFK_FULL_WAV \
  --output RESULT_JSON --runs 5 --profile --batch 128 --decoder ane \
  --allow-decoder-rounding --encoder-concurrency 4 \
  --decoder-reuse-outputs --decoder-cache-features
```

The exporter defaults to this 192-frame Fourier encoder. The ordinary library
factory and transcription CLI still use the CPU decoder; this performance
claim applies to the explicit benchmark configuration above. Library callers
can select the same measured runtime with `ParakeetTranscriber(bundle:
bundle, decoderPlacement: .ane, decoderOptions: [.reuseOutputs,
.cachedFeatures], encoderConcurrency: 4)` and bounded `transcribeBatch` calls.
The benchmark preserves all chunks and checks every run's tokens. Its explicit
rounding option permits the previously measured FP16 batch/scalar decoder
differences; it does not skip stability checking across measured runs.

Pinned inputs:

- NVIDIA `nvidia/parakeet-tdt-0.6b-v2`, revision
  `ae9ad07059c7c739ffaf932226a8fe64ae2620b0` (CC BY 4.0 weights).
- FluidAudio revision `5c51c5c93afff0d89594a2a93c3103e790ba648c`, the same
  dependency as Lexeme; default `AsrManager` and `AsrModels` configuration.
- Published FluidAudio V2 bundle revision
  `ee09c569f73759e6d44c9bd16766f477b2b36d39`. Its internals are not inspected.
- JFK reference from stt-bench-matrix revision
  `4689df1aec5dd0e96b223caf3a9a176675c10fa5`. Audio is JFK's “We choose to go to the Moon” speech, lasting 18 minutes 15 seconds.

`FluidAudioReference` is an isolated benchmark package, not a library dependency:

```sh
swift build -c release --package-path Benchmarks/Parakeet/FluidAudioReference -j 2
Benchmarks/Parakeet/FluidAudioReference/.build/release/FluidAudioReference \
  MODEL_DIRECTORY AUDIO_FILE 3 OUTPUT_JSON
```

It runs one full warmup followed by three timed file transcriptions, preserving
transcripts and thermals. Model loading/compilation is reported separately.
No FluidAudio implementation or model graph is consulted for optimization.

## Matched-duration comparison

The pinned FluidAudio public `ASRConstants` API reports 240,000 maximum samples
at 16 kHz (15 seconds), and 25 standard overlap frames at 1,280 samples per
frame (2 seconds). `ASRConfig.default.streamingThreshold` is 30 seconds; that
controls disk-backed loading and is not the encoder window duration.
Use `FluidAudioReference --configuration` to reproduce these observations.

The Core AI benchmark now defaults to fixed, contiguous 15-second chunks.
Export a 192-frame encoder shape for this experiment. Both harnesses can use
the exact same sample boundaries, with fresh decoder state for each chunk:

```sh
.build/release/parakeet-coreai-bench --model BUNDLE_192 --audio AUDIO_FILE \
  --output COREAI_JSON --runs 3 --profile --batch 16 --decoder ane \
  --allow-decoder-rounding --chunks /tmp/parakeet-chunks15.txt
Benchmarks/Parakeet/FluidAudioReference/.build/release/FluidAudioReference \
  FLUID_MODELS AUDIO_FILE 3 FLUID_JSON \
  --chunks /tmp/parakeet-chunks15.txt --concurrency 4
```

This is a controlled independent-chunk experiment, without overlap; it is not
FluidAudio's default long-file overlap/merge policy. Keep the normal file-API
benchmark alongside it. Four FluidAudio managers share the publicly loaded
models and process independent chunks concurrently; also measure concurrency 1.
Both controlled timings exclude file decoding/chunk planning. Chunk boundaries,
all text, and stability checks are saved in the reports. The fixed boundary
policy is confined to the benchmark; production chunking is unchanged.
Longer-duration experiments are deferred.

The specialized Core AI authoring lives in `Models/Parakeet`. It uses
Transformers 5.16.0 as an independent numerical reference with an explicit
NeMo subsampling adapter: NeMo does not mask intermediate subsampling outputs
within the actual tensor extent, while Transformers' helper does. In exported
static shapes only the region beyond that real extent is zeroed after each
convolution. Conformer padding masks still use the valid encoder-frame count.

The CPU decoder precomputes the first input projection over the fixed embedding
table. An optional bounded batch reuses matrix weights across chunks, preserving
each chunk's recurrent state separately. The benchmark checks batch token IDs
against separate decoding before accepting timings. GPU and ANE-preferred
decoder graphs are diagnostic alternatives; neither is assumed faster.

```sh
swift build -c release --product parakeet-coreai-bench -j 2
.build/release/parakeet-coreai-bench --model BUNDLE --audio AUDIO_FILE \
  --output OUTPUT_JSON --runs 3 --profile --batch 16
```

Core AI timings include the frontend, encoder, transfer and decoder. They exclude
file reading/chunk planning, which must be included in a final CLI comparison.
The FluidAudio file API includes those operations. Until the whole CLI pass is
measured, this scope difference must remain explicit. Compiler placement flags
are diagnostic claims; Instruments is required to verify actual execution.

## M3 matched-window measurements (2026-09-26)

Full “We choose to go to the Moon” recording, 18 minutes 15 seconds, 74 fixed contiguous chunks, one warmup and
three measured runs. Both controlled harnesses consume identical PCM chunks.
Numbers are medians; loading and compilation are excluded.

| Runtime | Encoder concurrency | Decoder batch | Seconds |
| --- | ---: | ---: | ---: |
| Core AI, ANE preferred | 1 | 16 | 3.855 |
| Core AI, ANE preferred | 4 | 16 | 3.677 |
| Core AI, ANE preferred | 4 | 32 | 3.226 |
| FluidAudio, independent chunks | 1 | public API | 5.105 |
| FluidAudio, independent chunks | 4 | public API | 2.068 |

All Core AI variants above emitted identical tokens. FluidAudio also emitted
identical text at concurrency 1 and 4. The Core AI harness checks each measured
run for stability and retains the separate FP32-graph decoder output; FP16
batched decoding differs from it in two chunks, including one word at a cut.

Whisper-normalized WER is 3.514% for the FP32 source checkpoint and 3.559% for
both Core AI and FluidAudio on these fixed cuts (78 versus 79 errors / 2,220
words). Primary benchmark normalization gives 4.191% for source/Core AI and
4.056% for FluidAudio. Equal aggregate WER does not imply identical errors.
FluidAudio's normal file API remains a separate baseline: 3.895 seconds and
2.117% Whisper-normalized WER, with its own overlap/merge policy. Fixed cuts
are a performance experiment, not an endorsed production quality policy.

A separate full-recording Instruments trace with serial encoder submission and
32-lane decoding captured ANE predictions within all 74 subsampling calls,
all 74 encoder calls, and all three decoder batches (271 decoder predictions).
It recorded zero target-process GPU intervals. Core AI's operation table was
empty in this trace; attribution uses our public signpost scopes instead.
The serial encoder estimate excludes padding: 16.30 TFLOPs useful work over
2.764 seconds, or 5.90 TFLOP/s (~31.7% of the provisional 18.6 TFLOP/s ceiling).
This is useful-work efficiency, not an ALU occupancy measurement. Concurrent
stage durations overlap; `utilization.py` rejects those reports.

Current negative experiments, with the same 192-frame capacity:

- Query tiles of 64: full recording regressed from 3.226 to 3.654 seconds.
- Four spatially batched encoder inputs: a block took 7.497 ms, versus 1.789 ms
  for one input; no per-input improvement. Eight inputs failed ANE compilation.
- Combining all eight heads in a single vectorized representation failed ANE
  compilation. It passed the FP32 authoring equivalence check.
- Native SDPA with the exact relative-position scores as an additive mask:
  GPU-preferred attention was 2.419 ms versus 1.105 ms for the existing ANE
  attention; a full block was 4.564 versus 1.789 ms. ANE-preferred compilation
  failed. This tests a direct replacement including BC1S projections and
  relative-position work, not an optimally re-authored GPU implementation.

`Models/Parakeet/export_probe.py` contains the isolated numerical experiments.
Each compiled microbenchmark validates finite outputs and relative error
against an independent FP32 result, with three warmups and at least five seconds
of measurements. Prefer numerical and placement evidence to a compute-unit
preference. Failed ANE compilation can silently leave a working fallback graph.

Apple's current [ANE authoring guidance](https://github.com/apple/coreai-models/blob/main/skills/skills/model-authoring/references/neural_engine_rules.md#per-head-attention)
describes per-head attention rather than a fused ANE SDPA path. The public
[Core AI authoring API](https://apple.github.io/coreai-torch/) supports graph
lowerings and custom Metal GPU kernels. We have not found a public custom ANE
kernel or SRAM-management API. Online-softmax tiling can still be expressed as
a graph; its fusion and memory residency are compiler decisions.

## Hypothetical 2 MiB attention working set

The scratch-budget experiment is in `Models/Parakeet/scratch_attention.py`.
It projects Q/K/V one head at a time, tiles queries while retaining all keys,
and splits the output projection into 128-channel groups. This preserves the
original attention context and FP32 mathematics; it changes scheduling and
tensor sizes rather than the model's receptive field. Weights remain W8A16.

The estimator includes residual/normalized inputs, retained head outputs,
Q/K/V, attention intermediates, relative-position weights and int32 gather
indices, and compressed plus expanded active projection weights. It reports
separate projection, attention and output phases. These assume projection
weights can be evicted before attention and normalized inputs are dead before
output projection. The compiler may schedule differently or introduce copies;
**these are logical estimates, not measured SRAM residency**. The 2 MiB
capacity itself is a hypothesis, not a hardware finding. The estimate covers
the attention region, not the other operations in a full Conformer block.

At 192 valid encoder positions, using identical inputs from JFK:

| Variant | Estimated attention-region phase peak | Attention ms | Full block ms |
| --- | ---: | ---: | ---: |
| Original | not constrained by this estimate | 1.113 | 1.741 |
| Head-local, query tile 32 | 1.875 MiB | 1.545 | 2.351 |
| Head-local, query tile 64 | 1.875 MiB | 1.418 | 2.281 |
| Head-local, query tile 128 | 1.883 MiB | 1.184 | 1.884 |
| Head-local, query tile 160 | 1.977 MiB | 1.169 | 1.839 |
| Head-local, query tile 192 (over budget) | 2.071 MiB | 1.275 | 1.878 |

Each run has three warmups and at least five seconds of measurements. Original
and query-160 results are medians of three run medians, including two additional
runs in forward/reverse order. Other candidates have one run. All reported
thermal states were nominal. Raw run medians, source asset hashes, observed
numerical errors and corrected estimates are retained in
[`scratch-attention-2026-09-26.json`](scratch-attention-2026-09-26.json).
The query-32/64/192 export manifests originally omitted the relative-position
index table; the consolidated report above includes it. That correction makes
query-192 an over-budget control.

FP32 transformed modules match the original with `rtol=1e-4, atol=1e-4`.
Compiled relative RMS error versus FP32 was 0.819% for attention and 0.752%
for the full block, matching the original probe's error. Every timed output
passed validation or bit-matched a previously validated output. All bounded
candidates have fully-ANE/no-GPU compiler flags. An Instruments trace of the
query-160 full block captured 2,391 calls, each containing one ANE prediction,
with zero target-process GPU intervals. This establishes placement, not SRAM
residency or arithmetic utilization.

The closest candidate is still about 5% slower for attention and 6% slower for
the full block. Smaller tiles regress further. This is consistent with extra
projection/tiling overhead outweighing any locality benefit, but no hardware
counter establishes the cause. Keep the original attention implementation;
there is no measured win to justify a full-model export of these variants.

Separately, `OnlineTiledAttention` in `export_probe.py` implements exact online
softmax over key tiles. Both 96-key prototypes (full and sliced relative
projection) passed FP32 equivalence but failed ANE compilation with
"Couldn't do topological sort". Their functioning fallback timings are
excluded from ANE results. This is a compiler failure for these graphs, not
evidence that the algorithm is impossible on ANE.

Reproduce with the Core AI authoring Python environment and local source
checkpoint; keep generated weights outside the repository:

```sh
python Models/Parakeet/export_probe.py --checkpoint SOURCE_CHECKPOINT \
  --audio JFK_20S_WAV --output /tmp/parakeet-scratch-probe \
  --frames 192 --batch 1 --parts attention block \
  --head-group 1 --query-tiles 32 64 128 160 192 \
  --out-chunk 128 --separate-qkv
xcrun swiftc -O -parse-as-library -target arm64-apple-macos27.0 \
  Benchmarks/Granite/GraphCalibration.swift Sources/STTCoreAI/CTC.swift \
  -o /tmp/stt-graph-calibration
/tmp/stt-graph-calibration \
  /tmp/parakeet-scratch-probe/block-s192-q160-b1/manifest.json \
  /tmp/parakeet-scratch-block-result.json
```

## Removing relative-position gather and decoder host work

`export.py` now defaults to `--relative-attention sinusoidal`. Use
`--relative-attention gather` to reproduce the original encoder; query-tile
experiments require that original mode. No Swift model format change is
required. Re-exporting changes the encoder asset; the subsampling and decoder
assets can be reused.

The winning encoder change is an exact algebraic reformulation in
`layout_attention.py`, not attention truncation. Originally, a projection
creates scores for all relative offsets, then gathers offset `q-k` for each
query/key pair. For sinusoidal positional encoding, project the query into the
original sine/cosine basis to obtain coordinates `a,b`, then use:

```text
a sin(q-k) + b cos(q-k)
  = (a sin(q) + b cos(q)) cos(k)
  + (b sin(q) - a cos(q)) sin(k)
```

This identity applies at every original frequency. Dense projections and
elementwise operations replace indexed lookup, retaining all 1,024 positional
coordinates, all keys, and the same masks. It deliberately performs more
arithmetic; that arithmetic maps substantially better to the ANE. Relative
projections remain FP16, as in the original export. Other weight compression
is unchanged. FP16 evaluation order changes, so real transcription validation
is still required.

At 192 frames, isolated attention fell from 1.113 to 0.575 ms and the full
Conformer block from 1.741 to 1.305 ms. The full 24-layer FP32 encoder has
relative RMS difference **1.92e-6** versus the independent source implementation.
Compiled microprobe relative RMS remained about 0.817% for attention and 0.752%
for the block, close to the original W8A16 errors.

The decoder change caches the FP16 embedding-gate table once and fills reusable
NDArray inputs directly using their physical strides. Previously it allocated
input tensors and converted/copied a 2,560-element embedding array for each
updated lane at every recurrent step. Each inference completes before input
mutation. This changes no graph arithmetic and preserved every JFK token.

Full JFK, same 74 fixed contiguous 15-second chunks, decoder batch 32, encoder
concurrency 4, three measured runs after warmup:

| Implementation | Median seconds | Decoder seconds | Encoder pipeline seconds |
| --- | ---: | ---: | ---: |
| Original, fresh control | 3.157 | 0.387 | 2.770 |
| Sinusoidal relative attention | 2.493 | 0.448 | 2.045 |
| Plus decoder input reuse | **2.386** | **0.312** | **2.059** |
| FluidAudio public API, matched chunks, concurrency 4 | 2.068 | — | — |

Stage columns are separate medians and need not sum to the total median. These
timings include the CPU frontend and all inference stages; file reading, chunk
planning, loading and compilation are excluded. No new FluidAudio internals
were inspected. The latest result reduces elapsed time about 24% versus the
fresh control, and remains about 15% slower than the matched FluidAudio result.

The new full-recording Instruments trace records ANE predictions in all 74
subsampling calls, all 74 encoder calls, and all three decoder batches (271
decoder predictions), with zero target-process GPU intervals. The separate
untraced serial encoder measurement takes 1.992 seconds. On the same useful
work count excluding padding and algorithmic extra arithmetic, that is
**8.18 TFLOP/s**, or **44.0%** of the provisional 18.6 TFLOP/s reference,
up from 31.7%. This is useful-work efficiency, not measured ALU occupancy.

One JFK chunk's wording/capitalization changed with the sinusoidal formulation.
Whisper-normalized WER stays at 79/2,220 = 3.559%; primary benchmark normalization
changes from 93/2,219 = 4.191% to 94/2,219 = 4.236%. Twelve additional disjoint
LibriSpeech clips produced identical token sequences in both encoder variants;
both score 4/253 = 1.581% with Whisper normalization. Two longer clips use the
same 15-second cuts in both variants. This small, single-speaker sample does
not establish broad quality equivalence. All measured JFK runs were stable,
and serial/concurrent modes matched. All 34 model-free Swift tests pass.

The encoder source asset grows from 626,970,559 to 659,475,065 bytes (+32.5 MB).
First preparation of the new encoder took 32.2 seconds; it is excluded from
inference timings. Decoder embedding caching adds about 5.2 MB of host data.

Negative experiments and diagnosis are retained as well:

- Replacing gather with reshape/slice relative shift stayed compiler-ANE but
  regressed to 3.054 ms attention / 2.632 ms block.
- Fused Q/K/V and native LayerNorm gave no clear benefit.
- Batching two, four or eight attention heads passed FP32 checks but failed
  ANE compilation; fallback timings are excluded.
- The projection-only relative-position probe took 0.191 ms; exposing its
  gathered output took 1.828 ms **with fallback**. That contrast pointed toward
  the lookup path, but cannot measure its ANE cost. The complete probability
  graph remained compiler-ANE at 1.030 ms. Partial-graph times are not additive.

[`layout-optimization-2026-09-26.json`](layout-optimization-2026-09-26.json)
contains run medians, individual times, numerical/accuracy checks, placement,
storage, and efficiency estimates. Reproduce the winning export with:

```sh
python Models/Parakeet/export.py --checkpoint SOURCE_CHECKPOINT \
  --audio JFK_20S_WAV --output NEW_BUNDLE --frames 192 --precision w8a16 \
  --only-stage encoder --relative-attention sinusoidal
```

Supply the unchanged subsampling/decoder assets from the original bundle when
using `--only-stage encoder`. `export_probe.py --factor-relative` reproduces
the isolated attention/block experiments.

## Continuing toward a 1.7-second full-recording target

The decoder/frontend experiments first reached **2.116636 seconds**, down from
2.385870 seconds. This is the same 18-minute 15-second JFK recording and 74 fixed,
contiguous chunks: 73 full 15-second chunks and one 0.320125-second remainder,
with no overlap or context changes. All runs use encoder capacity 192 and
concurrency 4. The main improvement below comes from decoding more independent
chunks in each recurrent prediction, preserving their individual states.

| Experiment | Decoder batch | Median total seconds | Decoder seconds | Encoder pipeline seconds |
| --- | ---: | ---: | ---: | ---: |
| Vectorized CPU frontend | 32 | 2.406206 | 0.347871 | 2.050156 |
| Plus fused subsampling/encoder graph | 32 | 2.424903 | 0.348352 | 2.076405 |
| Fused graph; reusable decoder outputs | 32 | 2.360560 | 0.290289 | 2.073789 |
| Fused graph; reusable outputs and cached FP16 features | 32 | 2.338233 | 0.267954 | 2.071934 |
| Separate encoder; both decoder reuse options | 64 | 2.270641 | 0.264847 | 2.005747 |
| Separate encoder; both decoder reuse options | 128 | **2.116636** | **0.113205** | **2.007744** |

These are medians of three warm runs, including the CPU frontend and all model
stages; file reading, chunk planning, preparation, compilation and warmup are
excluded. Stage values first sum each run's timing arrays, then take the median
across runs. Individual encoder/subsampling calls overlap, so their summed
durations are not wall-time contributions. The encoder pipeline column measures
the elapsed phase, including frontend, packing and readback. Separate stage
medians need not add to the total median. The previous matched FluidAudio
reference remains 2.067677 seconds; it was not rerun for this experiment.

Every measured run and every variant in the table above produced identical token sequences.
Compared with the previous 2.386-second implementation, frontend rounding changed
chunk index 65 (zero-based); that new difference has **not yet been scored**
against the reference transcript. The previously known batch/scalar decoder
differences at indices 12 and 15 remain. These checks do not establish broad
quality equivalence.

The batch-128 process footprint peaked at 268.4–275.3 MB across its three runs.
This is `phys_footprint` sampled every 20 ms: it can miss short peaks and does not
include all memory charged to Core AI/ANE system processes or the driver. It is
not the model's total resident-memory requirement. The first fused encoder
preparation took 36.9 seconds; subsequent cached preparations were much shorter
and are all excluded from the transcription measurements.

Isolated encoder probes retained complete attention and the same 192-frame
shape:

| Attention/block variant | Attention ms | Block ms |
| --- | ---: | ---: |
| Relative output on spatial axis | 0.674333 | 1.324292 |
| FP16 weights | 0.576042 | 1.309542 |
| Fold affine parameters and constants | 0.527417 | 1.280208 |
| Scale query and fold relative bias | 0.511458 | 1.274208 |

Spatial batching of the existing block measured 1.265667 ms for one chunk,
2.484417 ms for two, and 4.809875 ms for four: respectively 1.265667, 1.242208
and 1.202469 ms per chunk. These are isolated, numerically checked graph times,
not full-model results. ANE was requested; this snapshot does not treat the
request itself as independent placement verification. Full-model accuracy and
timing are required before adopting an algebra or batching variant.

The encoder phase still takes roughly two seconds. CPU frontend work is partly
overlapped, so its vectorization did not yield an equivalent reduction in total
latency. Further frontend optimization is paused; the unmeasured batched FFT
experiment was removed before committing the measured implementation. The focus is now encoder execution.
[`optimization-goal-2026-09-26.json`](optimization-goal-2026-09-26.json) preserves
individual runs, stage sums, source hashes, numerical errors and probe options.

## Finite Fourier relative-position basis

For a static S-position window, attention uses exactly 2*S-1 relative offsets.
`fourier_attention.py` represents their original projected table with its full
real DFT, retaining every offset and frequency. At S=192 this uses 384 real
coordinates instead of the preceding sinusoidal formulation's 1,024. The same
angle-subtraction identity then evaluates each query/key pair. This is a change
of finite basis, with floating-point reassociation; no context is removed and
no singular values or Fourier coefficients are discarded.

| Encoder | Decoder batch | Median total seconds | Decoder seconds | Encoder pipeline seconds |
| --- | ---: | ---: | ---: | ---: |
| Fourier, one spatial lane | 128 | **1.888696** | 0.108002 | 1.780641 |
| Fourier, four spatial lanes | 128 | 2.088701 | 0.080228 | 2.012336 |

These use the same 74 chunks, encoder concurrency 4, and three warm measured
runs. B1/B4 tokens match on every chunk; Fourier differs from the preceding
frontend/sinusoidal variant at rounding-sensitive chunk 65 and matches the older
2.386-second implementation's tokens. JFK scores are 94/2,219 errors under the
benchmark normalization and 79/2,220 under Whisper normalization, matching that
earlier implementation. All 12 additional speech clips remain token-identical.
The new full-recording Instruments trace has ANE predictions for all 74 encoder
and 74 subsampling calls, 92 batched decoder predictions, and zero target GPU
intervals. This establishes placement, not ALU occupancy. First total preparation took
31.7 seconds for B1 and 55.6 seconds for B4; neither is included in the table.
The full-recording regression outweighs B4's small isolated-block improvement.

Useful unpadded encoder work remains **16.296 TFLOPs** for every equivalent
implementation. Counting the dense operations authored at the static shapes
gives **17.008 TFLOPs** for gather, **18.528 TFLOPs** for the 1,024-coordinate
sinusoidal path, and **17.411 TFLOPs** for Fourier B1. Fourier B4 evaluates 76
lanes for 74 chunks, raising its count to **17.882 TFLOPs**. For basis width R,
relative projections cost `2*S*d*R + 2*heads*S*S*R` FLOPs per block; Fourier
changes R from 1,024 to 384. Rotations add 4.719 versus 1.769 million non-MAC
scalar operations per block. These are source-level mathematical counts,
excluding compiler transformations, weight decompression, layout copies and
most elementwise work; they are **not executed instruction counts or hardware
occupancy**. Summed concurrent call durations cannot serve as elapsed time.

Reproduce the scalar encoder candidate with `export.py --frames 192
--only-stage encoder --relative-attention fourier`. The experimental
`--encoder-batch 4` preserves scalar subsampling and packs independent encoder
lanes into H. Its exporter checks each lane against the source FP32 encoder
using different valid audio lengths and against separate scalar evaluation.

The final encoder experiments did not improve this configuration. Four-lane
N-axis batching took 2.014 seconds for the full recording, despite small
isolated-chain gains. Scalar encoder concurrency 1/2/3/4 measured
2.101/2.072/1.950/1.884 seconds in a separate matched sweep. Persistent spatial
grids, split convolution gates, unrolled depthwise convolution, and per-head
SDPA also failed to improve the four-block probes. The per-head SDPA graph did
compile with fully-ANE cache flags, but this does not establish flash attention
or a speed advantage. None of these alternatives replaces the scalar Fourier
configuration in the verification above.
