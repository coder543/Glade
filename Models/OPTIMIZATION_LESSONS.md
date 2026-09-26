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
