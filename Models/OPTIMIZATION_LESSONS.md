# Lessons from three Core AI speech runtimes

This is an engineering record for Granite Speech 4.1 2B NAR, Granite Speech
5.0 470M TurboCTC, and Parakeet TDT 0.6B V2. It deliberately excludes Silero.
Measurements below are from the M3 MacBook Air with 16 GB, macOS 27 build
26A428, and the installed beta Core AI toolchain. They are observations about
these graphs and shapes, not permanent rules about every Neural Engine.

The full JFK recording is 1,095.320125 seconds. **Do not compare the three
headline times as a controlled model ranking:** Granite uses 21 chunks of up
to 60 seconds; the fast Parakeet configuration uses 74 fixed 15-second chunks.
The Granite NAR file measurement includes reading and chunk planning; the
TurboCTC and Parakeet prepared-runtime measurements exclude those operations.
All warm numbers exclude compilation, preparation and warmup.

| Model | Successful changes | Verified warm result |
| --- | --- | ---: |
| Granite 4.1 NAR | Fused editor blocks, shared static shapes, wide pointwise projector work, whole-chunk encoder, streams; two-pass lifetime management | About 22 s for the full file |
| Granite 5.0 TurboCTC | Full finite Fourier relative attention, four original attention windows per group, two concurrent predictions | 2.267 s median |
| Parakeet V2 | Full finite Fourier relative attention at 192 positions, four concurrent scalar encoders, batched recurrent decoding and buffer reuse | 1.898 s median |

Detailed evidence: [Granite NAR](../Benchmarks/Granite/RESULTS.md),
[TurboCTC](../Benchmarks/GraniteTurboCTC/RESULTS.md),
[Parakeet](../Benchmarks/Parakeet/README.md). Later five-minute and AoT follow-ups
are reported separately in their benchmark directories.

## Start with model semantics, not a generic converter

- Keep each model specialized. NAR has a CTC draft, acoustic projector and
  bidirectional transcript editor; TurboCTC is an encoder with intermediate
  self-conditioning; Parakeet has a recurrent TDT decoder. A shared tensor
  layout is useful, but their orchestration and boundaries are different.
- Establish an independent FP32 reference from pinned upstream weights. Check
  parameter mapping, frontend normalization, padding masks, subsampling and
  final decoding before optimizing. Transformers' Parakeet subsampling helper
  masks intermediates differently from the NeMo checkpoint's original path;
  reproducing the checkpoint required an explicit adapter.
- Retain every audio sample and all intended attention context. A smaller
  static shape may remove padding; it must not silently remove context. A
  zero-halo whole-chunk encoder cannot be reused as independent temporal tiles.
- Long-context quality is a separate experiment. A coherent transcript is
  insufficient: NAR's initial full-recording context produced bad recognition.
  Its bounded chunk policy is part of correctness, not just memory tuning.

## What worked

### Change expensive representations before reducing mathematical work

Channels-first `[B,C,1,S]` tensors and pointwise convolutions often map well to
ANE. Preserve that layout through neighboring operations and minimize materialized
transposes. Project whole sequences before reshaping for the model's original
attention windows when possible. Granite NAR's projector improved when its
pointwise work used all positions while attention retained its window boundaries.

Relative-position lookup was a major opportunity in Parakeet and TurboCTC.
Replacing the query-dependent gather with dense projections, sine/cosine
rotation and an output projection made the graph faster even when it performed
more arithmetic. For an S-position attention window, the complete DFT of the
original `2*S-1` relative-offset table retains every value; at S=192 it uses
384 real coordinates rather than the sinusoidal formulation's 1,024.

This is **not frequency truncation or approximate attention**. Floating-point
reassociation still changes rounding and requires native checks. Relative
tables have opposite offset order in the two models; copying Parakeet's index
formula into TurboCTC unchanged would be wrong. Keep these constants in FP16.

The winner depends on length: the finite Fourier width grows as `2*S`, whereas
the original sinusoidal width is fixed. An optimization for a 15-second window
must be reconsidered for five-minute full attention. Neither formulation
removes the model's quadratic query/key interactions.

Parakeet's five-minute experiment also exposed a separate frontend scaling
problem: the initial subsampling convolution alone created about 495 MB of FP16
activations. Exact convolution tiles with a receptive-field halo removed its
GPU fallback while keeping the entire encoder context. Full-recording tokens
were unchanged and measured client-plus-ANE memory fell from 2.37 to 1.10 GB.
Local convolution tiling and cutting an utterance into independent attention
contexts are different operations; preserve normalization and intermediate
masks when doing the former.

### Fuse useful work and avoid repeated host round trips

Granite NAR's per-layer fused editor eliminated separate projection, attention
and finishing dispatches. Public `ComputeStream` chaining avoids per-layer
CPU readback. Whole-chunk encoder processing also removed repeated halo work:
the same full recording went from 93,600 to 67,200 graph frames per layer before
smaller shared shapes reduced it further to 58,400.

Vocabulary heads should process only positions used by the output. Argmax
partitions can return local IDs and scores instead of a huge vocabulary-logit
tensor. Preserve first-index tie behavior and represent local IDs exactly.
FP16 cannot represent every ID in a 100,352-word vocabulary; NAR uses bounded
2,048-entry partitions.

### Separate weight sharing, shape selection and concurrency

Multiple named static functions can share one source weight payload. Granite
NAR's five editor shapes added only 4.70 MB to roughly 1.43 GB of editor assets;
the four encoder shapes added 10.06 MB. Small inputs benefited much more than
the long recording: selected encoder shapes halved the 20-second clip time
in a paired comparison, but reduced the full-file time by about 4.6%.

Every shape still adds compilation and possibly retained runtime resources.
One small download does not imply one small prepared working set. Avoid adding
dozens of shapes without measuring first preparation and memory.

Bounded concurrent submissions improved utilization without changing input
context. TurboCTC benefited from two outstanding predictions; four did not
improve its final result. Parakeet benefited from four scalar encoder calls.
Physical batch layout is a separate choice: four-lane Parakeet encoder graphs
lost to concurrent scalar calls in the complete recording test.

For Parakeet's recurrent decoder, batch **independent utterances**, keeping each
utterance's state and frame advance separate. The winning short-chunk benchmark
uses a 128-lane decoder, reusable inputs/outputs, and cached FP16 features.
One long utterance does not become 128 independent decoder lanes. CPU, GPU and
ANE placement must be timed for the actual batch; a scalar-decoder conclusion
does not transfer to a large batch.

### Treat numerical range as an implementation problem

W8A16 reduced weight traffic/storage while retaining usable accuracy, but not
every projection tolerated compression equally. Both Granite implementations
retain Conformer convolution output projections in FP16 after native numerical
failures with those projections quantized. A large native error absent from
the quantized CPU graph is not automatically an ordinary quantization tradeoff.

NAR also needed range-safe RMS normalization and power-of-two rescaling around
the editor MLP. The ANE produced infinities where the quantized PyTorch graph
remained finite. Algebraic rescaling solved this without clipping activations,
discarding positions or altering context. Inspect intermediate layer errors;
final output finiteness alone would miss these problems.

### Manage resource lifetimes at recording scope

For offline NAR, run the encoder/projector over every preplanned chunk, retain
compact acoustic embeddings and drafts, unload that stage, then run the editor
over the chunks. The measured neural peak fell from 4.688 to 2.627 GB, with
unchanged output and approximately unchanged throughput. Loading/unloading
the networks for every chunk was much slower. The default spool stays in RAM;
disk spooling is optional, not necessary for the ordinary case.

Map the large input embedding table read-only instead of making an eager heap
copy. Prepared functions may retain intermediate storage after a call returns;
dropping only the returned tensor does not necessarily recover that memory.

## What did not work, or did not generalize

- **W8A8 as an assumed 2x win on M3:** the measured gain did not justify keeping
  it as a focus. Compressed weight bytes do not establish the multiplier's
  datatype or twice FP16 throughput. Retain W8A16 and W16A16 as useful controls.
- **Fewer GPU fallbacks alone:** smaller FP16 encoder tiles removed observed
  fallback but slightly worsened latency. Placement is necessary evidence, not
  a speed metric; extra dispatch, halos and memory traffic can outweigh it.
- **More fusion everywhere:** Parakeet's fused subsampling/encoder did not win;
  TurboCTC whole-model fusion simplified packaging but was not independently
  a latency improvement. NAR multi-layer fusion also failed to beat its best
  full-recording configuration. Always retest the complete path.
- **Small attention tiles:** Parakeet query tiles of 64 regressed full-file
  time. Head-local tiling under a hypothetical 2 MiB budget also lost. Logical
  live tensor size does not prove SRAM placement; the compiler controls that.
- **Vectorized heads and large physical batches:** several mathematically
  equivalent variants failed ANE compilation and ran fallback code. Some later
  per-head SDPA graphs compiled, but did not improve the tested workload.
- **SDPA means flash attention:** it does not. Earlier native SDPA lowering
  failed ANE compilation, and its GPU path was slower on short chunks. A later
  per-head ANE result establishes support for that graph, not a fused flash
  attention implementation or public SRAM control.
- **Dynamic shapes always beat padding:** a small graph specialized dynamically
  on ANE; `expectFrequentReshapes=true` instead selected GPU in that experiment.
  A real dynamic editor layer introduced small GPU intervals. Shared static
  functions were the validated zero-GPU path.
- **AoT compiler exit zero means success:** Granite NAR produced artifacts for
  all 59 assets, but 57 logged offline ANE failure. Their total size ballooned
  to about 20.95 GB including resources, and a tested failed encoder ran on GPU.
  A small FP16 control did succeed. Retry each new model, inspect diagnostics,
  execute it, and trace placement before calling an AoT artifact distributable.
  In the later Parakeet investigation, replacing a wide GLU projection followed
  by a split with separate value/gate projections fixed the offline compiler's
  slice failure. Both four-block and full-encoder exports then produced ANE
  regions. Successful offline ANE compilation still did not eliminate a long
  first-use device preparation. See the [AoT record](../Benchmarks/AOT.md).
  Granite 5 also needed separately projected vocabulary partitions. Watch tied
  weights: partitioning a projection can duplicate serialized constants that
  previously shared storage with another use of the same weight matrix.
- **Microbenchmark gains automatically compound:** isolated four-lane or
  algebraic block improvements repeatedly disappeared in complete recordings.
  Graph boundaries, retained buffers and concurrent scheduling change the result.

## Measurement traps and a repeatable workflow

1. Pin weights, exporter/runtime versions, audio hashes, chunk boundaries,
   precision and decoder options. Record all tokens and texts, not just WER.
2. Validate source FP32 versus rewritten FP32, then compiled versus source,
   then transcription WER on the same boundaries. Reordering FP16 arithmetic
   can change argmax at close decisions even when RMS error is small.
3. Warm up; measure several complete runs with thermal state. Keep file IO,
   preparation, first inference, cached loading and steady-state inference
   separate. Do not quietly compare different timing scopes.
4. Use Instruments to check actual ANE/GPU intervals. Compiler metadata is a
   useful diagnostic, not sufficient execution evidence. A trace adds overhead;
   do not mix traced latency into ordinary timing medians.
5. Count useful operations at **valid lengths**, excluding padded positions and
   extra arithmetic introduced by an equivalent implementation. Count authored
   operations separately. Neither number is a hardware instruction counter.
6. Do not divide summed overlapping call durations into throughput. Use elapsed
   wall time or an explicitly serial control. ANE busy time is not ALU occupancy;
   memory-bound execution can be busy with low useful FLOP/s.
7. Measure simultaneous current memory ledgers. On this Mac, ANE allocation
   often appears in neural **no-footprint** accounting; on the tested iPhone it
   appeared inside application footprint. Do not add unrelated lifetime peaks
   or describe client-only RSS/footprint as total model residency.
8. Measure compilation separately with one versus several functions and one
   versus several concurrent model preparations. Stale underlying ANE caches
   can force recovery and invalidate a supposed cold-compile comparison. Source
   hashes and asset-level progress/retry logs make this visible.
9. Keep a known-good bundle and raw reports. Archive/hash important artifacts,
   then remove identified losing exports and their diagnostic caches. Never
   sweep unrelated app caches or delete source audio to free storage.

Shipping code uses public Core AI APIs only. `AIModel`, `InferenceFunction`,
`NDArray` and `ComputeStream` provide useful orchestration, but the inspected SDK
does not expose arbitrary on-device ANE graph construction, custom ANE kernels,
or explicit scratchpad management. Python graph authoring still produces a model
asset. See the [public API investigation](../Benchmarks/Granite/COREAI_APIS.md).

## Follow-up: applying the lessons to Cohere Transcribe

Cohere is a fourth, separately implemented runtime. Its detailed experiment
record is in [Benchmarks/Cohere](../Benchmarks/Cohere/README.md). The earlier
three-model findings above remain unchanged.

The complete Fourier rewrite transferred well to the 48-layer, width-1280
encoder. The decoder needed its own design: a fused eight-layer cached graph,
with independent chunks sharing weights through batching. A CPU decoder was
correct but dominated latency; the batched ANE decoder won on this Mac.

Cache layout was more important than device selection. `[1, C, T, B]` made
batch-one caches enormous after innermost-axis padding. `[1, C, B, T]`, together
with loading only embeddings on the host, brought the 20-second FP16 experiment from 11.14 s and 10.74 GB to 0.62 s and 2.59 GB.
Small token projections still use the layout suited to their batch dimension;
one universal layout would sacrifice one of these workloads.

Grow caches with transcript length, preserve all previous states exactly, and
share weights among the static cache functions. This reduced full-recording
time from about 14.0 to 12.2 seconds without losing a single token. Output
buffer reuse saved memory; batching 32 instead of eight did not justify its
roughly 2 GB extra peak. Fusing all 48 encoder layers did not beat four stages
in a convincing way, despite removing three host dispatches per chunk.

Finally, preserve frontend differences. Cohere's dither is seeded by sample
count and follows Torch's CPU float normal-generation convention, including
redrawing the final partial block. Omitting it makes numerical discrepancies
harder to interpret. Its FP32 oracle also needed SDPA: this Transformers
version's eager path produced NaNs for fully masked padding queries.


## Distribution follow-up

Successful offline ANE compilation did not establish a useful first-load saving:
Parakeet still prepared for 584 seconds and Granite 5 for 654 seconds. AoT
outputs are excluded from releases and the generated compiled directories were
removed. Preserve source graphs and measurement evidence rather than shipping
an architecture-specific artifact without a demonstrated benefit.

When increasing a vocabulary, audit every path that carries token IDs. FP16
represents all integers only through 2,048. Parakeet V3's 8,192-token vocabulary
requires partition/local IDs in the batched FP16 decoder, while the FP32 scalar
path can return global IDs. Width-compatible recurrent layers do not make this
an unchanged V2 decoder conversion.

Published fast/quality bundles should carry their measured chunking/scheduling
policy. Otherwise a five-minute encoder can silently run sixty-second chunks,
or a batched decoder benchmark can turn into sequential CPU decoding in the CLI.
Performance tables must include short audio as well as long recordings: padding
and decoder batch reuse produce materially different behavior.

## Diagnose native activation accuracy separately from weight quantization

A Parakeet V2 quality fixture retained every reference token while its encoder
had 13.6% relative RMS error against FP32. Padding the same audio to 576 or
3,008 positions produced identical valid outputs, and equivalent LayerNorm
rewrites also produced identical outputs. Neither explained the error.

Returning intermediate block outputs located the sharp growth in the last
four layers. Feeding a captured native intermediate into the next diagnostic
graph separated local operation error from amplification of earlier errors.
In block 21's convolution branch, operations through batch normalization stayed
below 0.1% error, but SiLU raised it to about 1.95%. These comparisons use
identical quantized weights and exact captured inputs with FP32 arithmetic.

On the captured activation tensor, Core AI's preferred-ANE path gave the same
1.95% error for `silu(x)` and `x * sigmoid(x)`. The equivalent expression
`x / (1 + exp(-x))` reduced it to 0.044%; the tanh identity measured 0.087%.
This is an isolated numerical result, not yet a complete-model qualification,
placement result, or speed improvement. Check those separately before changing
shipping assets. An activation rewrite can change fusion or device placement.

The reusable diagnostics are `export_layer_diagnostic.py`,
`export_block_diagnostic.py`, `export_activation_diagnostic.py`, and
`Benchmarks/GraphDiagnostic.swift`. Exposed intermediates can themselves change
fusion, so compare the final diagnostic output against the production graph.
Here that difference was about 0.00013% on valid positions.

## Qualify multi-shape compilation on each physical device

Granite 5.0’s six-shape source worked on M3 but failed ANE compilation on
iPhone 15 Pro Max, silently loading a GPU implementation after ten minutes.
The Mac compiler’s split-GLU/partitioned-head workaround also failed on that
phone as a six-shape asset. Removing five entry points from that same program
left its 3,072-frame graph unchanged and produced a successful 113.4s load,
3.787s median full-recording transcription, and a complete 21-ANE/zero-GPU
trace. Tokens and chunk boundaries matched exactly. Source storage changed
very little because constants were already shared; specialization cost and
backend success changed dramatically. Public API preference and successful
model loading cannot establish ANE placement.

The single shape costs padding: on M3 the published bundle takes 0.119s for
the 20-second clip and 2.412s for the full recording. Keep those costs in the
release table rather than retaining timings from another shape configuration.
Related prior compilation may warm opaque driver caches; report observed
preparation separately from claims of a pristine cold start. Core AI’s
AssetError kind/debugMessage and an error dump are now logged for thrown
preparation failures, but a backend failure followed by successful GPU fallback
need not reach the Swift catch block. Further phone compiler investigation is
deferred; its exact failure cause is not established.

## Granite 5: qualify compiler workarounds separately from performance defaults

The single-3,072-frame iPhone ablation on September 27 kept every token and
chunk boundary identical with split-GLU and separate vocabulary projections
enabled or disabled independently. All four configurations ran near 3 seconds
for the full JFK speech; neither rewrite showed a meaningful speed advantage.
The three new variants prepared in 95–104 seconds, under the 180-second limit.
These are first observed loads, not proven pristine-cache times.

Separate final-head projections duplicate a tied constant: Granite's final CTC
head shares weights and bias with the earlier self-conditioning projection.
Splitting only the final head changes the serialized representation enough to
store 16,777,216 extra INT8 values and 32,768 extra FP16 values. The reported
neural footprint differs by 16,842,752 bytes. Split-GLU alone preserves constant
storage counts. Retain the simple shared form unless a measured compiler or
performance benefit justifies the rewrite; an AoT workaround need not be the
best source-asset default. The simpler graph is the September 27 release.

## Nemotron: persistent streaming tensors and limited weight reuse

For the 1.12-second tier, preserve projected K/V caches, convolution history,
subsampling history and RNNT state. Validate multiple consecutive updates
against the official source implementation, including cache rollover and the
last partial update. A correct initial chunk is insufficient. Delivering PCM
every 80 ms need not change the model's 1.12-second invocation cadence.

Public `InferenceFunction.MutableViews` and `run(outputViews:)` allow persistent
output allocations. Use the output descriptors' `preferredStrides` and keep two
distinct cache banks, including a correctly strided initial input bank. Reusing
packed buffers alone can leave repacking costs. This reduced full-speech latency
from 18.72 to 15.53 seconds without changing any emitted token or frame.

Singleton last dimensions can be expensive: subsampling state shaped
`[1, channels, frequency, 1]` had a 32-element physical row pitch. Changing only
the boundary layout to `[1, channels, 1, frequency]`, with internal reshaping,
reduced the full result further to 14.65 seconds. This is lossless cache packing,
not reduced model context. Physical padding does not by itself prove arithmetic
is executed on every padded slot.

Combined Q/K/V projection showed no clear encoder gain. Fusing subsampling into
the encoder produced identical transcripts but no end-to-end speed advantage
in the measured runs. Fewer API calls are an experiment, not a performance
guarantee. Retain the measured separate-graph winner.

Only 14 new positions reuse each block's weights. Useful arithmetic throughput
is about 1.60 TFLOP/s inside the encoder's measured ANE interval, roughly 8.6% of
the provisional M3 18.6 TFLOP/s reference. At W8, ideal weight-only intensity is
only 28 FLOPs/byte. This low ratio can coexist with high memory traffic; it does
not imply that over 90% of the engine is idle. Count actual positions and
runtime operations, not physical alignment padding or constant projections
already folded during export. Trace engine placement and host overhead
separately, and keep unpaced throughput distinct from realtime wake-up latency.

## Nemotron 3.5: distinguish stored history, visible history and quantization error

The multilingual checkpoint needs independent qualification: its vocabulary is
13,088 entries rather than 1,025, its semantic history is 56 rather than 70
positions, and it adds a language-conditioned projection. Copying the English
configuration would change the model. Upstream prompt dictionaries also include
adaptation slots; they are not all advertised transcription-ready languages.

On this M3, a 56-slot cache graph failed ANE compilation and silently loaded a
slower implementation. Storing 70 slots while masking every position older than
the latest 56 preserved the official FP32 result and compiled in about 28 seconds.
Padding storage can be useful when it changes backend compatibility; it must
never expand attention context or expose invalid cached positions.

The small output projector can amplify modest encoder errors. Raw native
encoder error was 0.64–2.50% relative RMS, but projected error reached about 17%.
Keeping the projector FP16 did not eliminate it. An independent FP32 run with
the same dequantized W8 encoder weights reproduced the amplification; native
versus that quantized reference was 0.18–1.99%. Do not dismiss a numerical gate
failure, or assume that it proves a compiler error. Separate weight error from
arithmetic error, and measure full-transcript accuracy against the original
source as well. Both full-speech outputs scored 71/2,220 Whisper word errors;
small multilingual samples still showed punctuation/character differences.

The larger vocabulary also makes CPU joint-network bandwidth significant.
Several frame decisions can share one matrix multiply while the predictor is
unchanged, but every nonblank emission invalidates speculative later decisions.
Blank reuse, repeated symbols, update boundaries and max-symbol limits need
explicit checks. Keeping each frame's vocabulary contiguous makes bias/argmax
reductions cheaper than a strided output. A short-clip gain did not reliably
predict full-speech gains, so choose the batch size from whole-recording tests.


## Nemotron: accelerator decoder and output allocation

Live inference has a different placement preference from offline transcription.
The CPU remains a useful control, but a small runtime advantage alone does not
justify waking it for every live update. Power savings require energy measurements;
latency does not establish them.

Export the LSTM predictor and vocabulary decisions together, and keep a joint-only
entry point for frames whose predictor state has not changed. Greedy decisions
still depend on earlier emissions: discard speculative later-frame decisions on
every nonblank. The multilingual vocabulary makes this particularly useful.

Allocate decoder outputs once with public preferred strides. Keep separate input
and output state banks and release stored references before mutable access to
avoid copy-on-write allocation. On the full speech, this reduced the ANE-decoder
English candidate from 17.30 to 15.16 seconds and multilingual from 20.02 to 17.58
seconds, preserving all tokens and emission frames. English CPU decode remained
slightly faster at 14.65 seconds; multilingual CPU decode was slower at 22.67
seconds. These are candidate measurements; verify the final packaged graphs and
trace decoder placement independently before making release placement claims.

FP16 cannot represent every integer in a 13,088-entry vocabulary exactly. Return
a small partition ID and a local index from the head, then reconstruct the token
ID on the host. Validate recurrent behavior against the official decoder, not
just random single-step tensor comparisons. The final ANE decoder preserved text
on all 13 short multilingual cases compared with the CPU control.
# Check intermediate finiteness, especially large projection outputs

V3 long-context subsampling could produce a few FP16 infinities while the final
encoder outputs remained finite and the transcript looked plausible. Final
outputs alone missed the failure: native encoder error was 16.7% relative RMS,
versus 2.37% from independently quantized FP32 weights. Checking each graph
boundary exposed the problem.

Scaling the projection weights down and restoring amplitude in the same graph
produced identical faulty native outputs. Moving restoration across the graph
boundary fixed it: divide the subsampling projection by 16, return that tensor,
and multiply by 16 on the host before the unchanged encoder. The compiler can
otherwise fold inverse scales; identical outputs are evidence consistent with
that explanation, not proof of its internal rewrite. The power-of-two host
restoration reduced native error to 2.52%, both 45-second/four-minute shapes
agreed on valid positions, and every intermediate stayed finite on the full
recording. Its full-recording cost was about 14 ms and is included in timing.

Keep this contract in model metadata (`subsampling_output_scale`), validate it,
and default to 1. It is a model-specific numerical requirement, not a reason to
rescale every model. Full-recording intermediate validation belongs in explicit
qualification runs; avoid copying all tensors during production timing.


## Nemotron 3 Diarization: preserve recurrent selection, then measure

This is separate from Nemotron ASR. With fast32/live and fast128/final policies,
FP16 Core AI beat the matching FluidAudio public-API baseline on the M3; see
[the measurements](../Benchmarks/NemotronDiarization/README.md). Both embedding
and the entire 31-layer encoder/head execute on ANE. The small arrival-order
speaker-cache updater remains on CPU.

- **Frozen logits are insufficient for recurrent qualification.** W8A16 passed
  isolated native logit checks but fast32 assigned speech to an extra slot on a
  multi-speaker recording: active-decision disagreement versus FP32 was 13.35%.
  FP16 reduced that to 0.085% with essentially unchanged runtime. Small numerical
  changes can alter discrete cache selection and all subsequent model inputs.
- **Tied selections need the correct ordering.** A stable full sort selected
  different copies of equally scored frames than the source CPU top-k. Equal
  multisets did not establish equal cache state: positions affect RoPE in the
  next call. Public C++ partial-selection operations reproduce the local source
  strategy; synthetic fixtures verify exact ordered cache hashes across growth,
  FIFO overflow and compression for both policies.
- **Preserve the convolution boundary after attention.** Padded positions must
  be zeroed after encoder projection and before the kernel-three upsampler.
  Attention masks alone do not prevent padding from affecting the last valid
  frame. Keep the centered first / uncentered subsequent audio-window contract,
  including the source's final-frame count.
- **Neither Q/K/V fusion nor query tiling helped this encoder.** On fast128,
  the complete file took 2.093 s with the simple graph, 2.138 s with fused Q/K/V,
  and 2.196 s with query tiles of 128. Output probabilities were bit-identical.
  The tiled graph also took longer in its first observed preparation. Keep
  experimental switches explicit rather than generalizing from other models.
- **Distinguish placement from utilization and energy.** Public signposts
  contain two ANE predictions per update and no target GPU intervals. These
  establish execution placement. Unpaced throughput does not measure phone
  energy or the delay imposed by lookahead; those need separate measurements.

## A successful Core AI load can preserve a failed ANE preparation

On iPhone 15 Pro Max, Parakeet V2 quality's first subsampling preparation logged
an `ANECompilerService` connection error, then returned a usable model in 0.76 s.
Subsequent cached loads continued using the GPU for both static shapes; the
encoder was already on ANE. This was not evidence that the subsampling graph
could not compile for ANE.

Invalidating only `subsampling.aimodel` with the public `AIModelCache.deleteEntry`
API and the same ANE-preferred options rebuilt it in 41.39 s. The encoder retained
its cache and loaded in 0.91 s. The full-recording trace then contained ten unique
ANE predictions, covering all five encoder and five subsampling calls, with zero
GPU intervals and an unchanged transcript. No graph or weight change was needed.

When investigating unexpected fallback, preserve the failure log and first trace,
then retry the affected asset in isolation before redesigning its graph. Never
infer successful ANE placement from a successful load or a fast cached reload.
Keep cache invalidation an explicit diagnostic; do not destroy valid expensive
specializations on every startup.

## Measure silence-guided chunking separately for each model

On the full Moon speech, searching the last 30 seconds of each four-minute
Parakeet quality chunk with CPU Silero reduced V3's Whisper-normalized errors
from 81 to 51. The five-second window reduced them to 64. V2 did not improve:
45 errors became 47 with either search window (benchmark normalization tied).
The same cut positions therefore have different consequences for two related
models. Context changes affect text throughout a chunk, not only at its edges.

Preserving all samples and the same five calls also preserved the existing
compiled shapes. VAD cost about 0.61 s for the 18-minute recording, bringing
V3's combined inference/read/planning time from 7.86 to 8.67 s with the longer
search. Include this cost when weighing an accuracy improvement; do not report
ASR-only timing as the complete policy cost. Repeated stable output and valid
timestamps establish reproducibility, not quality across other recordings.
See the [controlled comparison](../Benchmarks/Parakeet/SILERO_CHUNKING.md).

The subsequent six-recording check reversed the apparent case for enabling V3's
policy. Across about 150 minutes, V3 had 2,178 errors with fixed cuts, 2,277 with
the five-second search and 2,298 with the thirty-second search. V2's counts were
1,383, 1,438 and 1,390 respectively. V2's longer search helped five of six files,
but its one larger regression canceled the gains. Keep fixed cuts as the default
for both models. These internal English checks evaluate specific policies;
they do not establish a general conclusion about VAD. See the
[follow-up](../Benchmarks/Parakeet/SILERO_GENERALIZATION.md).

## Qwen3 ForcedAligner: parallel inference still has expensive text attention

- **Count the complete checkpoint and measure its stages.** The 0.6B model
  name does not include the full audio tower: the checkpoint contains about
  918M parameters. All supplied text is known, so timestamp prediction needs
  no autoregressive token generation. Nevertheless, its 28-layer text network
  consumed 74% of a measured short-input pass. Optimizing the small audio
  frontend would miss the dominant cost.
- **Preserve the two different attention contracts.** The audio encoder's
  original eight-second windows are independent. The text network instead
  attends causally across the complete audio/text sequence. Long-context
  prefill must retain each layer's keys, values and absolute rotary positions;
  splitting that sequence into unrelated chunks changes the model.
- **FP16 range needs explicit validation.** Source hidden activations exceed
  7,000, so directly squaring them in RMS normalization overflows FP16. Scaling
  by the per-position maximum before squaring preserves the mathematical norm.
  Transferring a power-of-two scale from gated MLP activations into the output
  projection weights also protects intermediate range. Check both intermediate
  tensors and final timestamp classes against the original implementation.
- **Bounded prefill is a memory/compute tradeoff.** A direct four-layer graph
  for 8,192 positions was stopped after 10.4 minutes of unfinished preparation.
  A 512-query prefill graph specialized successfully, but its 8,192-position
  attention capacity still consumes substantial work for shorter histories.
  A four-minute input ran at 35× versus about 151× for the short qualification
  set. This is evidence for further shape/layout experiments, not a reason to
  silently discard context.
- **Do not assume explicit attention tiling helps.** A 128-query subdivision
  made a four-layer prefill graph slower (108 ms versus 80 ms), and native
  numerical error increased despite accurate FP32 authoring. It was rejected.
  A successful conversion and ANE placement are insufficient qualification.
- **Keep host cache operations contiguous.** Replacing scalar history writes
  with row copies and fills left neural prefill graphs responsible for about
  90% of the long-input runtime. Further host tuning then had limited upside.
- **Separate timestamp accuracy from recognition quality and throughput.**
  These benchmarks supply text to the aligner. The short qualification matched
  1,579 of 1,584 reference boundaries exactly; the remaining five differed by
  one 80 ms class. Human-boundary error, source agreement, placement, preparation
  time and alignment-only latency are separate measurements. See the
  [aggregate report](../Benchmarks/Alignment/qwen-coreai-2026-09-27.json).

## Phonon-2: preserve trained quantization and the publisher's chunk policy

- **Few unique weights do not imply ordinary integer quantization.** Phonon's
  encoder rows contain `{0, ±lo, ±hi}` with varying `hi/lo` ratios. Another affine
  INT8 pass would change the trained values. Grouped palettes preserve them;
  verify every reconstructed FP16 weight instead of relying on a compression
  setting's name. Core AI Torch 0.4.2's packing helper lacks 3-bit support.
  An exact adapter can export a small 3-bit control, but its cached plan had no
  ANE regions. The qualified palette designs use 4- or 6-bit indices instead.
- **Palette grouping changes runtime cost.** On a real 1,024→4,096 projection,
  per-row LUT4 took 0.624 ms, two-row LUT4 took 0.368 ms and dense FP16 took
  0.269 ms. Eight-row LUT6 reached 0.251 ms but cost more bytes. These are
  isolated public-runtime measurements, not proof of full-model throughput.
  A subsequent 448-position, four-layer test measured 18.85 ms for two-row
  LUT4, 12.35 ms for dense FP16 and 9.89 ms for eight-row LUT6, all with the
  same numerical error. The complete LUT6 candidate then reduced the long-file
  pass from 4.47 to 2.46 seconds with identical tokens and timestamps. Fewer
  stored bits alone did not produce the fastest runtime.
- **Graph boundaries can make specialization practical without cutting context.**
  The monolithic 192-frame/per-row-palette encoder did not finish preparing in
  40.5 minutes. Six four-layer sections with two-row palettes prepared in
  59.4 seconds; the 448-frame version took 179.1 seconds. Those controls changed
  both partitioning and palette grouping, so the individual causes remain
  unresolved. Each section retains the whole chunk's attention context.
- **Do not trade chunk policy for an attractive speed number.** Fixed 15-second
  cuts gave 3.05-second whole-recording inference but 9.28% WER. The publisher's
  pause policy gave 4.47 seconds and 2.93% WER, matching the normalized FP32
  transcript. Its 50 ms RMS grid must remain globally anchored when a cut falls
  halfway through a block; fragmented audio delivery must preserve that grid.
- **Compare download bytes to download bytes.** The publisher's 163.5 MB is a
  compressed archive. An avoidable 83.9 MB derived embedding projection helped
  inflate the first Core AI bundle. Storing original decoder INT6 codes and
  deriving that projection once at load reduced its host sidecar from 126.2 MB
  to 13.2 MB. Outer lossless compression changes delivery size without altering
  neural computation. See [Phonon's qualification and size tests](Phonon/README.md).
- **The palette tradeoff carried over to A17 Pro.** On iPhone 15 Pro Max,
  LUT4/two-row and LUT6/eight-row took 5.35 and 3.08 seconds for the full Moon
  speech, with identical tokens and 493 ANE predictions apiece, zero GPU
  intervals. LUT6 also prepared much faster (73 versus 243 seconds observed;
  unchanged small-asset caches reused). Preserve both storage designs and
  measure on each target instead of choosing the narrowest indices by size.
- **Weights need not be graph constants.** Public Core AI tensor inputs let a
  compact source representation coexist with ordinary ANE matmuls. Keeping all
  264 original encoder records byte-for-byte and expanding to persistent FP16
  tensors reduced the complete Phonon bundle to 218.5 MB raw, 177.2 MB in the
  lossless LZRAVEN test. Full speech took 5.33 seconds with the same text and
  token IDs, 493 ANE predictions and no GPU intervals. The cost was about 2.2 GB
  of working memory versus 0.9 GB for LUT4. This changes storage and placement of
  the weights, not their trained values or chunk context. Native timing can
  still differ: eight word intervals shifted by at most 160 ms on the full
  reference after changing the relative-attention representation.
- **Compilation, size and runtime have different optima.** The external-weight
  bundle's six new encoder sections prepared in about 7.4 seconds apiece,
  49.7 seconds total including expansion and reused common assets. Cached
  preparation is dominated by 3.3 seconds of weight reconstruction and hash
  checking. Exact vector palettes and three-bit indices produced small control
  assets without ANE regions. A row-local index assignment kept LUT6 section
  speed and reduced its compressed size by 6%; that remains a section result,
  not a phone-qualified alternative.
- **MLX active memory omits reusable GPU buffers.** The publisher CLI reported
  1.76 GB peak MLX tensors and 3.09 GB peak RSS on the full reference. Public
  Metal counters instead showed 10.53 GB allocated, including about 9.24 GB
  cached for reuse; total attributed footprint peaked at 12.09 GB across the
  CLI run. Clearing that allocator cache after timing reduced footprint to
  2.30 GB while 1.296 GB of active tensors stayed loaded. Report active tensors,
  retained cache, and nonoverlapping process/accelerator attribution separately.
  Neither RSS alone nor RSS plus Metal allocation size is a valid total.

## Cohere Transcribe 2.0 Nano: ANE bandwidth, specialization time and graph structure

These M5 Max measurements (macOS 27, High Power mode, medians of three warm runs on
the 1,095.32 s JFK speech and its 20 s opening clip) isolate why a smaller
encoder-decoder model behaves differently from a TDT transducer on ANE and how
graph layout governs device-side specialization time.

- **Server-GPU rankings do not transfer directly across decoder architectures.**
  Nano’s 24-layer width-768 Conformer encoder already ran faster on ANE than
  Parakeet TDT V3’s 24-layer width-1024 encoder (1.23–1.26 s versus ~1.63 s for
  the full speech). Its slower whole-recording total came from the four-layer
  autoregressive Transformer decoder (~1.05–1.18 s versus ~80 ms for Parakeet’s
  two-layer LSTM TDT predictor/joint): each generated token streams every active
  lane’s full cross-attention KV cache (7.3 MB per chunk) and self-attention KV
  cache (1.0–4.2 MB per chunk), totaling ~50 GB across 3,001 tokens at batch 16.
  High-bandwidth server HBM makes that traffic negligible; on ANE (~50 GB/s
  effective streaming bandwidth), it dominates long recordings while short clips
  (where only one lane’s cache is read) favor Nano (99.5 ms versus 105.2 ms).
- **Avoid FP32 casts in masked normalizations to keep alignment heads on ANE.**
  `BoundaryHead`’s masked GroupNorm previously cast to FP32 and fell back to GPU
  (5.55 ms per chunk). A two-stage mean reduction (`mean(dim=1).mean(dim=3) /
  density`) with per-chunk max-abs prescaling (`clamp_min(eps_root * 500) * 0.25`)
  stayed in pure FP16, compiled 100% to ANE, and cut latency to 2.17 ms with
  matching boundaries.
- **Project large alignment vocabularies on the host over only decoded classes.**
  The Layer-8 CTC timestamp head has 14,965 classes, producing 13.4 MB/chunk of
  logits on ANE even though Viterbi alignment only inspects the ~80 unique classes
  present in a chunk’s decoded text. Tapping the compact Layer-8 hidden state
  (0.69 MB/chunk) out of the fused encoder and computing only the active class
  rows via memory-mapped FP16 weights and Accelerate `sgemm` cut alignment across
  all 36 chunks to 4.4 ms and cut 16-lane peak memory from 1,983 MB to 1,358 MB.
- **Batched attention with `N=1` and C-axis softmax halves compilation time.**
  Unrolling eight attention heads in a Python loop duplicated every attention
  subgraph 8× per layer across both the 24-layer encoder and every decoder
  entry point. Replacing the loop with batched 4D matmuls (`[1, kv_heads * B,
  ...]` with `N=1` and no GQA KV replication) while keeping `softmax(1)` along
  the channel axis compiled 100% to ANE, cut `encoder_0` specialization from
  22.9 s to 17.1–18.0 s, and nearly halved 7-entrypoint `decoder_step`
  specialization (from ~25 s to 13.0–13.6 s) with bit-exact tokens. Switching
  softmax to the last axis (`softmax(-1)`) instead caused all seven decoder entry
  points to fall back to GPU.
- **Every extra shape bucket multiplies specialization cost.** Adding a second
  256-frame bucket alongside 448 frames, plus batch 32 and scalar cache 64,
  pushed Nano’s cold preparation to 96.1 s (25 entry points) for only ~20 ms on
  the 20 s clip and 53 ms on the 18-minute recording. Dropping the 256-frame
  bucket, batch 32, and scalar cache 64 brought the bundle to 13 entry points
  (100% ANE) while keeping batch 4 solely for continuous slot-refill tail
  compaction (dropping batch 4 saved only 3.8 s of compilation but cost +160 ms
  during tail drain). Because `anecompilerd` serializes the ANEC backend pass,
  3–4× concurrent preparation did not scale linearly, but 2-way overlapped
  preparation (starting `encoder_0` and `decoder_step` first) hid CPU frontend
  passes and brought full cold preparation to 34.8 s (versus 54.8 s previously).
- **Documented dead ends for Cohere V2 Nano:**
  - *Layer-8 CTC self-speculative drafting:* `aux_ctc.heads.8` was trained with
    Bayes-Risk CTC strictly for forced alignment; class 8834 has a 4× weight-norm
    outlier that outscores blank by +786 on every frame, and ~7,947 classes fire
    above blank unconstrained, making unconstrained CTC argmax unusable for drafts.
  - *INT8 cross-attention KV inputs:* failed `ANECCompile()` and fell back to GPU
    (8.16 ms versus 4.23 ms on ANE).
  - *W4A16 decoder weights:* compiled to ANE, but saved only 12 ms on the
    18-minute recording and 0.6 ms on the 20 s clip while changing tokens on
    12/36 chunks because decoder latency is KV-bandwidth bound rather than
    weight-bandwidth bound.
  - *4D RMSNorm and constant prescaling:* collapsing 5D RMSNorm to 4D regressed
    encoder pipeline latency by 15–25 ms, and replacing dynamic max-abs prescaling
    with a fixed scale `<= 0.125` underflowed `variance_epsilon` into FP16 NaNs.
  - *20-second chunking on long speech:* even the unmodified published bundle hit
    the 512-token decoder cap on an awkward 20 s cut of the JFK speech; retain
    35 s chunks for long recordings.

## Cohere Transcribe 2.0 (Full): W8A16 SwiGLU accumulator overflow on ANE

- **Why naive W8A16 corrupted the 48-layer encoder on ANE while FP32 stayed clean.**
  In PyTorch FP32, simulated W8A16 across all 48 encoder layers had only 2.6%
  projected RMS error, yet on real ANE the 20 s clip collapsed to repeated
  fragments (48.3% RMS error) and the 18-minute speech exhausted the 512-token
  cache. Stage-by-stage isolation traced the blowup to `encoder_2` (layers
  32–47), and layer activation profiling showed SwiGLU intermediates
  (`silu(gate(y)) * up(y)`) reaching 1,455–3,649 in layers 5–12 and **14,701.8
  in layer 45**. Because ANE executes W8A16 `down_proj` as FP16
  `conv2d(mid, w_int8)` *before* applying the per-channel scale, any
  intermediate above `65,504 / 127 ≈ 515` can overflow the unscaled FP16
  accumulator (`14,702 × 127 ≈ 1.87M`).
- **Exact power-of-two rescaling preserves accuracy without FP16 weight fallback.**
  Multiplying `up(y)` by `1/64` in FP16 before gating and scaling
  `down_proj.weight` by `64` (preserving any bias and leaving `up_proj`'s own W8
  scale untouched to avoid FP16 subnormals) reduced layer 45's intermediate to
  `229.7` (`229.7 × 127 = 29,172 < 65,504`). Against PyTorch FP32, the native
  ANE W8A16 encoder achieved lower median/p90 frame error (9.80% / 25.8%) than
  the ANE FP16 encoder (10.76% / 29.0%), tied FP16's exact **1.982%** WER on the
  18-minute JFK speech (zero word differences across 2,201 words), and matched
  18/18 multilingual fixtures bit-for-bit.
- **Compute-bound W8A16 still transforms memory and mobile viability.** On M5 Max
  the 48-layer width-1280 encoder is compute-bound, so W8A16 added only ~175 ms
  over the optimized FP16 encoder while cutting bundle size from 3.9 GB to
  2.1 GB and 16-lane peak memory from 5.88 GB to 3.57 GB. Combined with three
  16-layer stages (removing the two 1-layer tap splits), batched `N=1` heads,
  pure-ANE `word_boundary`, host `word-timestamp.f16`, and 2-way overlapped
  preparation, cold preparation fell from 137.3 s to 87.1 s on M5 Max (15/15
  ANE), and the full 2B model ran cleanly on both iPhone Duo (145.0× at `B=4`,
  3.31 GB peak) and iPhone 15 Pro Max (65.4× at `B=4`, 3.07 GB peak) with
  bit-identical tokens to M5 Max.
