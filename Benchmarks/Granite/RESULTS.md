# Granite Core AI measurements

Measurements in progress, 2026-09-25. Hardware: MacBook Air M3, 16 GB;
macOS 27.0 (26A428), Xcode 27.0 (27A266a). These results do not establish
performance on other chips or an optimal implementation.

## iPhone 15 Pro Max

The A17 Pro phone (iOS 27.0, 24A437; public Core AI architecture `h16p`)
completes the entire 1,095.320125-second recording with the same W8A16 bundle,
CPU Silero, 60-second chunk policy, and a 20-second warmup. No valid positions,
tokens, or samples are removed. Only function-handle residency changes: each
network retains its selected static shape, releasing previous handles on a
shape change. All 59 source assets and their shared weights remain unchanged.

| Full-file pass | End-to-end time | Thermal state | Sampled app footprint peak |
| --- | ---: | --- | ---: |
| 1 | **40.877 s** | nominal → nominal | 5.756 GB |
| 2 | 50.297 s | nominal → serious | 5.768 GB |
| 3 | 55.881 s | serious → serious | 5.751 GB |

All three passes match the Mac's complete transcript, every token ID, all 21
chunk boundaries and all 17,525,122 consumed samples exactly. WER is unchanged:
52 / 2,219 words (2.343%). All passes stay in the foreground, with Low Power
Mode disabled. The thermal progression prevents treating these as three
equivalent nominal-temperature speed measurements. Placement has **not** been
traced on the phone; selecting ANE and inspecting one cached editor's compiler
flags do not establish full-recording execution placement or utilization.

Cached preparation takes 2.900 seconds. Immediately afterward, app footprint
is 3.551 GB, including a 3.472 GB neural-footprint ledger. That neural ledger is
already part of the app footprint on this phone; adding them double-counts it.
The 50-ms sampler reports at least 674 MB remaining app allowance during these
passes. The peaks are sampled, not an exact maximum or a total-system memory
measurement. Why execution requires this much memory is under investigation;
it is not explained merely by the parameter count or long recording duration.

The standalone harness initially lacked the public increased-memory-limit
entitlement already present in Lexeme. Adding it raises the phone's reported
application allowance from about 3.54 GB to 6.44 GB (6 GiB). There is no custom
memory cutoff. With all shape handles retained, the short clip completes in
0.706, 0.531 and 0.729 seconds, but a full-recording attempt is terminated with
signal 9. Its last periodic snapshot is 5.49 GB; that is neither the actual
peak nor evidence that iOS kills this app at 5.49 GB. No matching termination
report was recovered, so the exact cause of that termination is unconfirmed.

Selecting one shape's handles leaves initial preparation memory essentially
unchanged, but permits all three full-file passes above to finish. Direct/interleaved
inference uses this policy by default for supported whole-chunk fused ANE
bundles on iOS; the recording API now stages the networks separately and
retains all shapes within its active stage. Explicit overrides support
controlled comparisons. No Lexeme LLM memory preference was changed.

The initial preparation's 2,357-second wall time includes existing encoder
cache hits and a phone-call suspension. It is **not a cold, uninterrupted
compilation measurement**. Normal uncached assets in that run take roughly
21 seconds per four-shape encoder and 34 seconds per five-shape editor. The
harness now displays and saves progress per asset, records foreground changes,
and keeps the screen awake while testing. Models and caches stay installed for
later work; the memory investigation continues on the Mac at the user's request.

Raw reports and exact comparisons: `iphone-15-pro-max/full-active-shapes/`,
`short-increased-memory/`, `preparation-memory/`, and `scores.json` on the
scratch share. [Harness instructions](iOS/README.md).

## iPhone two-pass follow-up

A fresh physical-iPhone run of the explicit disk-backed two-pass harness on
2026-09-25 at 22:21 CDT completes all 21 JFK chunks and 17,525,122 samples.
Drafts, tokens, text and chunk boundaries match the Mac reference exactly.
The runtime retains all shapes within each separate stage. No LLM memory
preference or custom memory guard is involved.

| Measurement | Result |
| --- | ---: |
| Sampled app footprint peak | 4,060,318,184 B |
| Task lifetime app footprint peak | 4,063,791,592 B |
| Minimum sampled application headroom | 2,382,132,760 B |
| Session excluding warmup | 30.026 s |
| VAD + acoustic/editor passes | 27.099 s |
| Lossless disk handoff | 44,830,720 B |

The app becomes active 0.257 s after startup and remains active thereafter;
the conservative foreground validator therefore flags this session. Treat the
time as diagnostic, not an uninterrupted controlled benchmark. Thermal state
stays nominal and Low Power Mode is off. The phone's neural ledger is included
in app footprint and must not be added again. All model resources unload,
leaving 181 MB app footprint and zero neural attribution. Reports and exact
comparisons are archived under `iphone-15-pro-max/two-pass-disk/`.

The production `STTRecordingTranscriber` now defaults to this stage ordering
for supported fused ANE bundles, but keeps the handoff in RAM on both platforms.
Disk storage is opt-in. The public implementation preserves capacity-driven
subdivision, cancellation cleanup, bounded input PCM, and ordered transcript
callbacks. It reports encoding and editing progress. All 27 model-free tests
pass, including both handoff modes, subdivision, short tails and failure cleanup.
These measured phone memory/timing numbers describe the earlier disk harness,
not a fresh measurement of the production in-memory path.
The public CLI with default scheduling and RAM handoff also completes the full
JFK file on macOS with all 21 boundaries, drafts, token IDs and consumed samples
matching the reference exactly (`two-pass-memory/public-default-comparison.json`).

## Two-pass offline memory experiment

The proposed recording-wide stage split works on the M3 without changing any
draft, final token, chunk boundary, or consumed sample. First prepare only the
encoder, CTC head and projector; process all chunks in recording order; write
each chunk's projected acoustic FP16 values to a temporary spool, retaining
small draft/offset records; release those functions; then prepare the editor and final head and
process every spool record in order. Input embeddings are loaded with the
editor and released at runtime unloading. No ANE values or function handles
escape into the spool. The original per-chunk inference and experimental staged
path use the same acoustic/editor methods, graphs, shapes and quantization.

Fresh-process measurements on the complete 1,095.320125-second JFK recording,
with all shape handles retained within the active stage:

| Measurement | Interleaved chunks | Recording-wide two-pass |
| --- | ---: | ---: |
| Reference-boundary replay: prediction and bounded I/O | 20.666 s | 20.267 s |
| Fresh Silero planning plus prediction and bounded I/O | 21.224 s | 21.213 s |
| Session with Silero, cached loading and final unloading | 23.876 s | 25.064 s |
| Peak neural attribution, Silero run | 4.688 GB | **2.627 GB** |
| Peak client footprint, Silero run | 2.121 GB | **1.238 GB** |
| Temporary acoustic payload | None | **44,830,720 bytes** |

The two-pass neural peak is **44.0% lower**, and client peak is **41.6% lower**
in the Silero comparison. These macOS counters are separate attribution
categories, not figures to add into total-system physical memory or directly
substitute for iPhone application footprint. This experiment did not run on the
phone. All four runs begin and end thermally nominal and match all 21 reference
drafts, final token arrays, decoded texts, boundaries and 17,525,122 samples.

The complete two-pass Silero session spends 0.749 s preparing/running VAD and
planning boundaries, 0.440 s preparing the acoustic stage, 13.763 s in the
acoustic pass plus spool writes, 1.362 s releasing that stage and loading the
editor, and 6.701 s in the editor pass plus spool reads and decoding. The total
also includes bundle/tokenizer setup and final unloading. Approximately 0.57 s
of explicit 20-second warmup is excluded; compilation and a final one-second
diagnostic settling wait are excluded. These are single paired diagnostic
runs, not clean multi-trial medians or evidence of a throughput improvement.
Model assets remain on the network share, resolving to the same originals;
only the input embedding table is a SHA256-verified local file to avoid the
previously established network-share heap-copy artifact. Spooling is local.

In the boundary replay, acoustic neural allocation reaches 2,061,369,344 bytes.
Editor preparation is 1,955,446,784 bytes, rising to 2,626,535,424 after warmup.
The old acoustic allocation disappears during stage loading without inserting
a sleep at the transition. The final diagnostic settling sample reaches zero
neural attribution. Thus the peak matches the larger stage rather than their
sum, despite deferred resource destruction immediately after `unload()`.

`TwoPass.swift` remains an explicit disk-backed benchmark. It plans with the
production CPU Silero/chunker, or replays a reference's boundaries, and fails
on a capacity miss rather than silently truncating a draft. The production
recording API now uses the same stage ordering with RAM handoff by default,
while preserving recursive capacity subdivision and cancellation cleanup.
Final transcript output starts during the second pass. The optional lossless
spool has tests for bit preservation (including negative zero and subnormals),
metadata, overwrite prevention, truncation and invalid dimensions. No model
data or audio is checked into Git.

Build the explicit benchmark with the existing cache namespace:

```sh
xcrun swiftc -parse-as-library -O -whole-module-optimization \
  -target arm64-apple-macos27.0 Sources/STTCoreAI/*.swift \
  Benchmarks/Granite/MemoryLog.swift Benchmarks/Granite/TwoPass.swift \
  -o /tmp/granite-two-pass/granite-tiled-native
```

Pass `--model`, `--audio`, `--reference`, `--output`, `--memory-log`,
`--warmup`, `--mode two-pass|interleaved`, and optionally `--vad`. The reference
is a `ChunkedNative` report containing `runs[0].segments`. `--active-shapes`
is available but was not used for these measurements. The executable name
matters for public Core AI cache reuse. Preparation checks used a separate
process before the measurements. Raw reports, counters, logs and theoretical
payload accounting are in `two-pass-memory/` on the scratch share.

### Comparison with mathematical storage needs

The current compiled constant payloads, excluding program metadata and private
driver caches, plus the external FP16 input table are:

| Numerical payload | Bytes |
| --- | ---: |
| Encoder layers | 488,971,216 |
| Initial CTC head | 103,166,740 |
| Acoustic projector | 79,896,808 |
| Editor layers | 1,427,623,200 |
| Final vocabulary head | 205,730,388 |
| External FP16 input embedding table | 411,041,792 |
| **Total, all stages** | **2,716,430,144** |
| **Acoustic stage only** | **672,034,764** |
| **Editor stage including input table** | **2,044,395,380** |

This is numerical storage, not a guarantee of resident memory. The original
tied embedding weights are represented both by a separate FP16 input table
and the quantized output head in this implementation. Read-only mappings also
need not have every page resident, particularly for the input table's sparse
row lookups. A naive calculation of unique parameters times one byte misses
these distinctions, FP16 exceptions and other graph constants.

Live activations are much smaller than multiple gigabytes. At the largest
3,200-frame encoder shape, one 1,024-channel FP16 hidden state is 6.55 MB, its
4,096-channel feed-forward expansion is 26.21 MB, and the four encoder states
kept for the projector together take 26.21 MB. Encoder attention retains the
model's local 200-frame windows. At the largest 1,024-position editor shape,
one hidden state is 4.19 MB and all 16 heads' dense FP16 attention scores total
33.55 MB; keeping separate softmax probabilities doubles that last amount.
Exact tiling/fusion can reduce simultaneous storage. The vocabulary head
already uses bounded 32-position, 2,048-vocabulary partitions.

Inference does not mathematically need a separate copy of every layer's scratch
at once, a persistent autoregressive KV cache, or saved training activations.
With every current weight resident and effective buffer reuse, the mathematical
budget is about 2.72 GB plus tens to a few hundred MB of live tensors; separating
the stages instead starts from the larger stage's 2.04-GB numerical payload.
Neither is a demonstrated Core AI resident-memory target: compiler layouts,
weight repacking, program storage and retained per-function/per-shape buffers
add costs not determined by tensor dimensions alone.

Measured all-stage neural allocation alone is 4.688 GB versus 2.305 GB of graph
constants (the external input table is outside that comparison). Preparation
accounts for 0.905 GB above that payload, and first prediction retains another
1.478 GB. These are observed differences, not a complete identification of
each buffer or proof that every excess byte is avoidable. Staging demonstrably
removes the acoustic stage's retained cost; the editor's internal resource
overhead remains an optimization opportunity.

## Mac memory attribution follow-up

Public task/rusage counters now distinguish current allocations from lifetime
peaks and sample every 20 ms, with checkpoints after model initialization,
function loading, network stages, shape replacements and unloading. The M3
reports these neural allocations in its `neural_nofootprint_total` ledger;
the phone instead includes its neural ledger in application footprint. Client
and neural columns below are separate attribution counters, not a sum of
total-system physical memory or a directly comparable iPhone app footprint.
See [the accounting details](COREAI_APIS.md#resource-ownership-and-memory-accounting).

The full model has **3,210,395,648 bytes of neural allocations after preparation**.
Its first 20-second warmup retains another **1,477,509,120 bytes**:

| First-warmup stage | Additional retained neural allocation |
| --- | ---: |
| 16 encoder layers | 747,110,400 bytes |
| Projector | 59,310,080 bytes |
| 40 editor layers | 671,088,640 bytes (16 MiB per layer) |
| CTC and final vocabulary heads | No additional charge at these checkpoints |
| **After warmup** | **4,687,904,768 bytes total neural attribution** |

That neural allocation stays flat throughout the subsequent complete recording
with all shapes retained. Thus this substantial working-memory cost is already
present for a 20-second clip; it is not caused by holding 18 minutes of audio.
Heads may have preallocated or temporary storage not exposed by the retained
delta; zero growth here does not mean zero head working memory.

Isolated real-weight probes confirm the lifetime behavior. Editor layer 0
increases from 43,728,896 to 60,506,112 neural bytes on first prediction. Encoder
layer 0 increases from 67,043,328 to 112,918,528 bytes. Both retain that level
after repeated predictions, 20-ms idle waits and small/large/small shape changes.
Loading all function handles or only the selected handle has the same initial
allocation. Releasing all handles and waiting one second returns neural
attribution to zero. All six output hashes per component match between residency
policies; repeated outputs match exactly within each shape. These synthetic-input
probes measure allocation lifetime, not ASR accuracy or execution placement.

Fresh-process full-recording measurements use the existing 21 boundaries, the
same warmup and source bundle, with logging enabled. Boundary replay omits VAD
and pause search, so these are instrumented inference comparisons rather than
new clean end-to-end medians. Both runs remain thermally nominal.

| Function residency | Full recording | Client lifetime peak | Neural lifetime peak |
| --- | ---: | ---: | ---: |
| All shapes | 22.195 s | 2.522 GB | 4.688 GB |
| Selected shapes | 33.680 s | 1.200 GB | 4.688 GB |

The selected policy reduces client peak by **1.323 GB**, while its neural peak
is essentially unchanged (an 180-KB transient difference). It spends **11.199
seconds in 28 shape-replacement scopes**, accounting for most of the 11.485-s
latency increase. All tokens, complete text, every boundary and all 17,525,122
samples match the earlier Mac reference exactly. This validates a real memory
versus reload-latency tradeoff; macOS's default remains the faster all-shape
policy. It does not establish the same reload penalty on the phone.

All-shape client allocations grow as the recording exercises its shape
functions, then plateau across many repeated chunks. At full-runtime unloading,
client footprint falls from 2.510 GB to 606 MB immediately and 584 MB after one
second; neural attribution reaches zero. Selected-shape unloading similarly
returns neural attribution to zero. These controls locate substantial memory
in retained runtime resources, not extra model parameters. The exact internal
buffer inventory remains opaque to these public counters.

The network share adds a separate measurement artifact. `Data.mappedIfSafe`
copies the 411,041,792-byte embedding table into client memory in this setup.
Using a SHA256-verified local copy of **only that table**, with every Core AI
asset still resolving to the same original source, lowers runtime-creation
footprint from 471.84 MB to 60.57 MB and all-shape peak from 2.522 GB to 2.112 GB.
Neural allocation is unchanged, the recording takes 22.095 seconds, and all
outputs still match exactly. The temporary table copy is removed after analysis.
This is not a shipping runtime change or a phone memory optimization; phone
model storage is already local.

The phone's per-editor preparation delta of 51,118,080 bytes happens to equal
the dense INT8 matrix size plus one FP16 hidden-sized buffer for each of its
five shapes (about 619 MB across 40 layers). That numerical match is a useful
clue, **not an identified allocation inventory**; the M3's isolated delta differs.
The Mac establishes substantial per-layer working storage and per-shape retained
resources, but does not assign every byte of the phone's 5.77-GB peak. A later
phone stage trace would be needed for that exact breakdown. Changing function
or stage lifetimes is a more direct next memory experiment than altering audio
context or quantization.

Before these measurements, stale ANE cache entries required rebuilding. The
cache-maintenance helper uses four concurrent preparations, followed by fresh
benchmark processes; compilation is excluded from all inference measurements.
The interrupted repair logs and a resumed 956.33-second repair are retained,
not presented as a controlled cold-compilation benchmark. No system compiler
service was terminated. Raw JSONL, per-case results, source inspection,
summaries and exact comparisons are in `macos-memory/` on the scratch share.

## Shared shapes and whole-chunk encoder

The full 1,095.320125-second JFK recording now takes **21.53 seconds median**,
or **21.92 seconds with CPU Silero**. This is a warm end-to-end measurement of
the production Swift inference runtime, including WAV reads, chunk selection,
features, both networks and decoding. Preparation and a 20-second warmup are
excluded. All runs use W8A16 with the existing FP16 Conformer output-projection
workaround. No model context, valid tokens or audio samples are removed.

| Configuration | Three full-file times | Median |
| --- | --- | ---: |
| Refreshed fused 1,024-position control | 33.059, 32.769, 32.943 s | 32.943 s |
| Shared static editor shapes | 31.480, 30.811, 30.704 s | 30.811 s |
| Shared shapes + wider projector linear operations | 29.886, 30.044, 29.718 s | 29.886 s |
| Above + whole-chunk encoder stream | 22.015, 21.472, 21.531 s | **21.531 s** |
| Above + CPU Silero | 21.846, 21.922, 22.773 s | **21.922 s** |

The matched energy-chunker comparison reduces latency **34.64%**, reaching
50.87 times real time. Every emitted token and all 21 chunk boundaries match
across all 15 runs, including Silero. All 17,525,122 samples are consumed, with
zero capacity retries. WER remains **52 / 2,219 = 2.343%** against the pinned
benchmark reference. Thermal state is nominal. This does not establish broad
ASR accuracy or performance on another chip.

The editor selects the smallest fitting shape from 288, 704, 832, 928 and 1,024
positions. The full recording uses those last four shapes 4, 13, 3 and 1 times,
respectively. All 40 layers use named static functions sharing one weight
payload per asset. The editor source assets total 1,435,156,936 bytes, only
4,698,206 bytes more than the fixed-shape version. Initial preparation took
1,075.21 seconds in this benchmark process; sharing weights does not eliminate
per-shape compilation. The final bundle's later cached preparation took
0.862 seconds. Ahead-of-time compilation was not changed or tested here.

The projector now performs pointwise projections and feed-forward operations
over all positions, reshaping only for the original per-window attention.
Windows still cannot attend to one another. FP32 authoring relative RMS error
against the earlier formulation is 5.80e-7; the W8A16 ANE probe is 0.004968.
Its standalone median is 13.60 ms. End-to-end timing, rather than that isolated
number, determines the table above.

The encoder graph is 3,200 frames wide and accepts each existing chunk whole.
Its pointwise Q/K/V projections run over the complete width. Attention executes
in groups of four original 200-frame windows, with no change in receptive field.
The runtime chains all 16 layers on a public `ComputeStream`, retaining the four
hidden states needed by the projector and the pooling output. It avoids
per-layer Swift readback and the old 200-frame halos at every tile boundary.
Across JFK, graph frame work falls from 93,600 to 67,200 positions per layer
(28.21% less); actual audio contains 54,766 feature frames. Chunks remain at most
60 seconds. The whole-chunk path rejects inputs beyond its graph capacity and
does not repeat a zero-halo graph on separate pieces of one chunk.

Simply widening the original encoder to 3,000 or 3,200 frames failed ANE
compilation and fell back, taking 70.65 and 72.71 ms in the first-layer probes.
The revised layout passes authoring equivalence at 4.01e-7 relative RMS,
and its first-layer ANE error is 0.04057, consistent with the corrected encoder
baseline. It takes 35.73 ms. This experiment changes both projection layout and
attention batching; it does not isolate which change fixes the compiler error.

### Placement, arithmetic estimates and memory

A separate full-recording trace with CPU Silero takes 23.765 seconds and contains
**1,844 ANE predictions, zero target GPU intervals and no ambiguous attribution**.
Silero executes 2,140 CPU calls. The traced timing is excluded from clean medians.

| Stage | Runtime scope | ANE interval sum | ANE predictions |
| --- | ---: | ---: | ---: |
| Encoder stream | 13.279 s | 12.305 s | 336 |
| Editor stream | 6.377 s | 5.505 s | 840 |
| Projector | 0.943 s | 0.735 s | 57 |
| CTC head | 1.044 s | 0.858 s | 439 |
| Editor head | 0.630 s | 0.547 s | 172 |
| CPU Silero | 0.604 s | 0 s | 0 |

ANE intervals cover 83.94% of traced wall time. That is **not ALU occupancy**.
`estimate_dense_work.py` counts dominant exported encoder/editor arithmetic,
including padding, relative-position projections, attention products and halo
work, using two operations per multiply-add. It excludes normalization,
nonlinearities, copies and quantization overhead. Encoder work is 60.570 TF,
or 4.922 TFLOP/s over its ANE intervals, approximately **29%** of the locally
validated 17.2515-TFLOP/s dense reference. Editor work is 54.530 TF, or
9.906 TFLOP/s, approximately **57%** of that reference. These are useful graph
arithmetic rates, not hardware instruction counts, memory-bandwidth readings
or measured occupancy. Compiler padding can add further executed work.

The optimized clean run reports 2.094 GB lifetime peak client footprint and
4.279 GB lifetime peak neural footprint. The refreshed fixed-shape control
reports 1.334 GB and 3.428 GB respectively; the shared-editor-only run reports
2.234 GB and 3.739 GB. These OS attribution counters are **not additive**, include
preparation/warmup, and do not establish total system memory. Wider encoder
execution improves throughput while increasing the reported neural peak.

The encoder remains the largest opportunity: narrower shared shapes, fusion
across consecutive layers, buffer reuse and queue depth merit experiments.
The current result is not evidence that all remaining headroom has been used.

Reports outside Git: `sttcoreai-shared-editor-control.json`,
`sttcoreai-shared-editor-full.json`, `sttcoreai-shared-wide-projector-full.json`,
`sttcoreai-whole-encoder-full.json`, `sttcoreai-whole-encoder-silero-full.json`,
`sttcoreai-whole-encoder-placement.json`, `sttcoreai-shared-optimization-scores.json`.
See [reproduction instructions](README.md#shared-shapes-and-whole-chunk-export).

### Encoder queue-depth follow-up

The 22-second implementation is checkpointed in commit `37833f7`. A subsequent
balanced sweep compared encoder queues of 1, 4, 8 and 16 layers using the same
graphs, full recording and energy-based chunk boundaries. Each measurement used
a fresh process and one 20-second warmup. All **12 full transcriptions match
every committed reference token, boundary and consumed sample count**.

| Maximum enqueued encoder layers | Three measurements | Median |
| --- | --- | ---: |
| 1 | 22.657, 22.608, 22.594 s | 22.608 s |
| 4 | 21.583, 22.731, 22.545 s | 22.545 s |
| 8 | 22.415, 22.585, 22.715 s | 22.585 s |
| 16 (unchanged default) | 21.363, 22.428, 22.680 s | **22.428 s** |

The order was 16/4/8/1, then 1/8/4/16, then 8/16/1/4. Absolute timings drifted
across the session despite nominal thermal status; this is not a controlled
comparison against the earlier 21.531-second median. Nearby controls provide
no consistent benefit from smaller queues, so the default remains 16.
Median lifetime peak client attribution was 1.918–1.920 GB and neural
attribution was exactly 4,279,484,416 bytes for every run. These nonadditive
counters include preparation/warmup. Queue barriers provide no meaningful
peak-memory improvement in this experiment.

Cached preparation took 0.361–0.604 seconds during the completed sweep. Before
it, several editor specializations failed to load their underlying cached ANE
models and did not finish internal recovery during diagnostic waits. Deleting
the affected public Core AI cache entries and rebuilding allowed the runs to
complete. The cause of the underlying cache invalidation remains unresolved;
this manual repair is not a new shipping runtime behavior. Compilation and
these interrupted preparation attempts are excluded from the table. The runtime
already retries a reported load error after deleting that entry through the
public cache API. Later shared-encoder preparation demonstrated this automatic
recovery progressing through stale editor entries; the interrupted diagnostic
attempts do not establish that manual deletion was necessary.

There is still a concrete padding opportunity. Keeping the same 21 chunks,
2,400/2,800/3,200-frame encoder shapes would execute 58,400 frames instead of
67,200, **13.10% less padded encoder work**. Shapes at every 200-frame boundary
would execute 56,800 frames, a 15.48% reduction. These are arithmetic estimates,
not measured latency gains or validated exports. A short-input shape can be
added without affecting this full-recording histogram.

The optimized regular-file distribution, including CPU Silero, is
`release/granite-4.1-nar-w8a16-ane-optimized` on the scratch share. Its 185 copied
files total **2,729,239,489 bytes** and were SHA256-verified against the validated
source assets; `SHA256.json` and `PROVENANCE.json` record the copy. No model
weights are committed to Git. The full placement trace is archived and verified
under `native-traces/`; its local trace/XML intermediates were removed.

Reports outside Git: `encoder-queue-sweep/summary.json`, its twelve per-run
reports, and `encoder-padding-opportunity.json`.

### Two-layer fusion and shared encoder shape probes

The first two whole-chunk encoder layers take **75.650 ms** as separate graphs
chained through `ComputeStream`, versus **74.946 ms** in one fused graph. These
are 20 alternating measurements per mode after three warmups, excluding
compilation and host element readback/oracle checks. All outputs are finite and
**bit-identical between modes**, with relative RMS 0.045940 against the same
unquantized FP32 oracle. FP32 authoring equivalence is 6.07e-7. This approximately
0.9% prefix gain is too small to justify a production encoder rewrite on its own.

The trace has no target GPU intervals. The first 19 calls per mode each contain
two ANE predictions for the separate graphs and one for the fused graph. Some
later scopes contain extra ANE activity; the hardware table has no PID field,
so those additional intervals cannot be assigned conclusively. The common
one-versus-two pattern supports reduced dispatch, while the clean timing shows
that most execution cost remains inside the ANE graphs.

A separate first-layer experiment puts four fixed encoder functions in one
asset. All process the same 1,000 valid acoustic frames with different padding:

| Encoder capacity | Clean median, 29 calls after first use | Relative RMS vs FP32 |
| --- | ---: | ---: |
| 1,200 | 15.907 ms | 0.0420631 |
| 2,400 | 28.896 ms | 0.0420631 |
| 2,800 | 35.606 ms | 0.0420631 |
| 3,200 | 38.940 ms | 0.0420631 |

All 120 separately traced calls have **one ANE prediction and zero target GPU
intervals**. The source is **31,120,560 bytes**, versus 30,490,874 for the fixed
3,200-frame layer: a 629,686-byte increase. Its public cache is approximately
31.3 MB and marks all four functions fully placed on ANE. This supports shared
source/cache weights; it does not measure private driver weight duplication.
Preparation of this probe took 23.960 seconds. The full model has not yet been
validated with shared encoder shapes at this checkpoint.

Reports outside Git: `encoder-prefix-2-results.json`,
`encoder-prefix-2-placement.json`, and
`encoder-shared-shapes-probe/{results,traced,placement,cache-audit}.json`.

### Full-model shared encoder shapes

All 16 encoder assets now support 1,200/2,400/2,800/3,200-frame functions sharing
their weights. The runtime selects the smallest fitting capacity. Encoder-only
exports reuse the same 40 editor assets, projector and heads; the model already
consists of 59 separate `.aimodel` files.

A single prepared runtime compared fixed 3,200-frame selection with automatic
selection in three alternating pairs. All functions remained loaded for both
policies. One full-recording warmup preceded timing, and a 20-second warmup
preceded every measurement. Both policies used CPU Silero and identical chunks.

| Input | Fixed encoder, three times | Selected encoder, three times | Median change |
| --- | --- | --- | ---: |
| Full 1,095.32 s recording | 23.035, 22.961, 22.807 s | 21.900, 21.316, 22.281 s | **22.961 → 21.900 s (−4.62%)** |
| 20 s clip | 0.802, 0.818, 0.925 s | 0.422, 0.401, 0.408 s | **0.818 → 0.408 s (−50.08%)** |

Every selected pass is faster than its paired fixed pass. All twelve timed runs
match every reference token, chunk boundary and consumed sample count. All are
at macOS thermal state 1 (fair), following compilation; these are paired
comparisons, not clean absolute comparisons with the earlier nominal-temperature
21.53/21.92-second measurements. The full-file WER is unchanged because its
tokens and boundaries are identical.

The full recording selects 2,400 frames six times, 2,800 ten times and 3,200 five
times. Exported encoder frames fall from 67,200 to **58,400**, 13.10% less work;
dominant encoder arithmetic falls from 60.570 to **52.638 TF**. Valid acoustic
frames remain 54,766. The short recording uses 1,200 frames. Editor shapes and
all attention contexts are unchanged.

Encoder source assets occupy **496,108,193 bytes**, versus 486,045,411 for the
single-shape encoder: **10,062,782 additional bytes**, about 0.37% of the whole
bundle. Their public Core AI cache occupies 498,997,319 bytes. The complete
59-asset cache occupies 2,328,696,892 bytes, excluding embeddings, private driver
storage and resident memory. All 267 entry functions carry fully-ANE/no-GPU
compiler flags; flags alone are not execution measurements.

Initial full-model preparation took 1,442.46 seconds, including recovery of
unchanged editor caches. Its immediate cached relaunch took 0.775 seconds. The
paired full-file experiment later required 1,146.36 seconds after further cache
load failures; the following short comparison loaded in **0.762 seconds**.
These long preparations do not isolate the incremental cost of encoder shapes.
Logs establish successful automatic recovery, not the cause of cache invalidation.
Ahead-of-time compilation and persistent cache policy were not changed.
The traced relaunch loaded in 0.386 seconds. An optional nominal-temperature
clean repeat attempted after tracing encountered missing underlying ANE cache
programs again and was stopped during preparation; it produced no timings and
is excluded. The sequence does not establish that tracing caused the invalidation.

The paired full-file process reports **2.769 GB** lifetime peak client footprint
and **4.688 GB** lifetime peak neural footprint. These counters are nonadditive
and include preparation, warmups and both policies with all functions retained;
they cannot establish the per-policy memory difference.

A separate full-recording trace takes 21.474 seconds at nominal thermal state.
It preserves the reference tokens/boundaries/samples and contains **1,844 ANE
predictions, zero target GPU intervals and zero ambiguous temporal matches**.
ANE intervals cover 83.24% of recording wall time. Encoder scopes total 11.470
seconds, containing 10.440 seconds of ANE predictions: **5.042 TFLOP/s**, or
**29.23%** of the local 17.2515-TFLOP/s dense reference. This remains a ratio of
dominant graph arithmetic to prediction time, not measured ALU occupancy. Smaller
shapes chiefly reduce padded work; they do not demonstrate higher peak utilization.
Editor ANE intervals total 5.449 seconds, or 10.007 TFLOP/s and 58.01% of that
same reference. Projector and vocabulary-head work remain outside these FLOP
estimates.

The importable distribution is
`release/granite-4.1-nar-w8a16-ane-shared-encoder` on the scratch share. Its
185 copied files, including CPU Silero, total **2,739,302,343 bytes** and were
SHA256-verified against the tested sources. The provenance pins runtime commit
`85ca530`; verification manifests accompany the bundle. The prior optimized
distribution is retained. Both new traces are archived with per-file hash
verification under `native-traces/`, and their local trace/XML intermediates
were removed. Cleanup removed 2,002,146,904 bytes of obsolete benchmark caches,
retaining cache entries for both validated bundles and Silero. No source weights,
user recordings, app caches or compiler services were removed.

Reports outside Git: `encoder-shape-comparison-single-process/{runs,summary}.json`,
`encoder-shape-comparison-short/{runs,summary}.json`,
`sttcoreai-shared-encoder-{initial,short-cached,work,cache-audit,traced,placement}.json`.

### Ahead-of-time compilation on M3

The public `AIModel.deviceArchitectureName` returns **`h15g`** on this Mac.
Using `coreai-build 3600.83.1` and the installed Metal toolchain
`com.apple.dt.toolchain.Metal.32023.921.5`, every asset in the verified shared-
encoder release was compiled sequentially with:

```sh
xcrun coreai-build compile component.aimodel --platform macOS \
  --min-deployment-version 27.0 --preferred-compute neural-engine \
  --architecture h15g --output component.h15g.aimodelc
```

**This did not produce a usable ANE distribution.** The compiler exited zero
for all 59 assets, but 57 reported `ANECCompileOffline() failed` with
`aneCompileStatus=1` and `CompilationFailure`. All 16 encoder layers, all 40
editor layers and the editor vocabulary head failed. The CTC head and projector
had no such error and carry fully-ANE/no-GPU compiler flags. Compiler flags
remain diagnostics rather than execution measurements.

| Logical, uncompressed storage | Source release | AoT output, including failures |
| --- | ---: | ---: |
| All 59 Granite assets | 2,320,408,104 bytes | 20,532,384,473 bytes |
| Same unchanged auxiliary resources, including CPU Silero | 418,894,239 bytes | 418,894,239 bytes |
| Bundle equivalent | **2,739,302,343 bytes (2.74 GB)** | **20,951,278,712 bytes (20.95 GB)** |

The complete failed output is **7.65 times** the source release size. This is
the measured sum of all outputs, not an extrapolation from one layer; generated
assets were deleted after recording their file sizes, except for diagnostic
controls retained for runtime checks. It is **not** a size estimate for a future
working ANE AoT bundle. The previously measured working on-device Core AI cache
is 2,328,696,892 bytes for these 59 source assets, excluding private driver
storage. Its layout cannot simply be treated as a portable AoT distribution.

The first shared encoder asset expands to 252,035,779 bytes, and the first
shared editor asset to 392,843,238 bytes. A fixed-shape W8A16 encoder also fails
(85,771,263 output bytes), as does an earlier FP16 encoder control
(111,095,974 bytes). Therefore this failure is not limited to shared shape
functions or to the W8A16 export. Those encoder controls differ in graph shape
and do not isolate a particular failing operation.

A small four-convolution FP16 control succeeds, growing from 526,819 to 547,951
bytes and containing an offline ANE region. This establishes that the installed
AoT path can produce ANE code; the failure is not universal on this installation.
Its runtime oracle checks pass, and its trace contains **30 ANE predictions in
30 calls, with zero GPU intervals**.

The shared encoder's `.aimodelc` loads through the public Swift `AIModel` API
and passes the existing FP32-oracle checks at all four capacities. Its Instruments
trace records **120 calls, zero ANE predictions and 1,744 GPU intervals** within
those calls. That directly confirms fallback for this representative failed
artifact. It does not change the earlier source-model ANE placement result.

Apple documents [AoT as reducing on-device specialization work](https://developer.apple.com/documentation/coreai/compiling-core-ai-models-ahead-of-time),
with some on-device work still required. An [open community report in Apple's repository](https://github.com/apple/coreai-models/issues/205)
describes the same exit-zero/offline-ANE-failure symptom for linear INT4 on M4
Max; our INT8 and FP16 cases do not establish the same underlying cause.
Apple also documents [storage-pressure purging of default cache entries](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching).
That makes low storage a plausible contributor to the earlier repeated
preparations, but it does not prove why underlying ANE programs disappeared.
The public persistent cache policy remains a separate, untested option here;
it should not be assumed to fix every driver cache failure or survive OS updates.

The three traces were archived on the scratch share and verified against every
source file's SHA256 before deleting their local trace/XML copies. Subsequent
cleanup removed another **1,758,674,620 logical regular-file bytes** of failed
AoT assets, local comparison copies and eight identified diagnostic cache
entries. This is in addition to failed outputs deleted during the size sweep.
Small compiler diagnostics, inventories and the successful FP16 control are
retained. Production caches, validated source bundles, checkpoint and audio were
not removed. Local available space after cleanup was approximately 57 GiB; that
reading is not a measurement of bytes reclaimed by the experiment.

Raw size inventory, compiler logs, source hashes, controls and representative
runtime/placement reports are under `aot-h15g/` on the scratch share. The size
script requires explicit `--measure-fallbacks` to continue past an offline ANE
failure, since the tool's exit code alone is insufficient.

### Preparation: fused graphs versus separate assets

The same first two or four encoder layers were exported as a single fused graph
and compared with the existing individual-layer assets. Both use the unchanged
3,200-frame context, four-window attention batches, and W8A16 with FP16
Conformer output projections. Four-layer FP32 authoring relative RMS is
7.63e-7. Source assets were copied to local storage before measuring, so these
preparation times exclude network file reads.

Four rounds alternate layer count and fused/split preparation order. Every
public-cache-cleared run is immediately followed by a cached run in a fresh
process, for **16 processes total**. Preparation measures `AIModel` creation
plus `loadFunction`; it excludes tensor loading, cache deletion and inference.
Cache clearing uses only the public API in this benchmark's own namespace.
Lower-level compiler caches are not forcibly cleared, so these are not claims
of completely cold physical compiler state.

| Prefix | Split preparation, four runs | Fused preparation, four runs | Median split → fused |
| --- | --- | --- | ---: |
| 2 layers | 14.351, 14.307, 15.766, 14.459 s | 14.286, 14.476, 15.271, 14.646 s | **14.405 → 14.561 s (+1.08%)** |
| 4 layers | 28.369, 29.062, 29.417, 29.033 s | 29.399, 35.458, 32.158, 30.029 s | **29.048 → 31.093 s (+7.04%)** |

Fresh-process cached preparation medians are **10.17 ms split / 7.02 ms fused**
for two layers and **18.99 ms / 8.94 ms** for four. All cached runs load
successfully without rebuilding. Thermal state is nominal through the first
three rounds; the fourth transitions to fair during four-layer preparation and
remains fair. The slower four-layer fused preparation occurs in every round,
including both preparation orders. Fused source sizes are slightly smaller:
60,184,894 versus 60,812,891 bytes for two layers, and 119,573,396 versus
121,456,939 bytes for four.

Every run validates finite outputs against the FP32 oracle and reports equal
FP16 arrays for fused and split execution (relative RMS between modes: zero).
Relative RMS against FP32 is 0.045940 for two layers and 0.051946 for four;
these are intermediate-tensor checks, not WER measurements. As a secondary
measurement, the median of eight process-level inference medians per layout
is 72.779 → 72.247 ms for two layers and 146.798 → 142.383 ms for four. Each
process alternates modes for 20 timed predictions after three warmups.
These small prefix gains are not a measured full-recording speedup.

A separate four-layer trace records **92 ANE predictions across 23 split
calls and 23 ANE predictions across 23 fused calls, with zero GPU intervals**.
All four split graphs and both fused-prefix graphs carry fully-ANE/no-GPU
compiler flags. A fresh cached four-layer process after tracing also succeeds,
preparing the split path in 66.27 ms and the fused path in 8.62 ms without
missing-program errors. This short sequence does not establish long-term cache
retention or the cause of the earlier full-model failures.

This experiment finds no compilation advantage from fusing these prefixes.
It does not measure a single graph containing the complete model or merely
putting independent functions inside one `.aimodel` container. The production
runtime and its 59 assets remain unchanged. In particular, these results do
not establish that graph splitting caused the earlier 19–24-minute full-bundle
preparations, which included many shapes and missing-cache recovery.

Packaging remains a separate decision: Core AI already supports multiple entry
functions in one asset, as the production shape buckets demonstrate. The tested
prefixes **fuse computation**, so they do not answer how an otherwise identical
container holding all model functions would behave. The concrete current reason
for split assets is granular source identity and cache recovery: the runtime's
public cache-deletion call targets the failed asset, rather than one entire-model
container. Earlier multi-entrypoint INT8 failures involved different layouts and
do not prove a consolidated version of today's model would fail. There is no
demonstrated requirement for exactly 59 assets. The library already accepts one
model-bundle directory; one downloadable archive can preserve that interface
without changing the validated graphs. Archive import is not implemented by
these benchmark changes.

Raw manifests, all per-process timings/checks and the aggregate report are in
`encoder-compilation-comparison/` on the scratch share. The reusable driver
is `benchmark_encoder_compilation.py`; `EncoderFusion.swift` provides explicit
cache clearing and preparation-order controls.

### Concurrent preparation through public APIs

`PreparationConcurrency.swift` uses a bounded Swift throwing task group around
public async `AIModel` creation followed by `loadFunction`. Four independent
3,200-frame encoder assets are copied locally, and every benchmark process
clears those four entries in its own public cache. Two reverse-order rounds
compare 1/2/4 requests in flight; separate benchmark processes remain sequential.
Lower-level compiler caches are not forcibly cleared.

| Concurrent preparation requests | Two four-asset preparation times | Median | Reduction versus serial |
| --- | --- | ---: | ---: |
| 1 | 29.142, 29.253 s | **29.198 s** | — |
| 2 | 27.815, 26.549 s | **27.182 s** | **6.90%** |
| 4 | 25.523, 26.184 s | **25.854 s** | **11.45%** |

All six runs are at nominal thermal state. The four-way result is faster in
both rounds, but it is not four times faster. The recorded request intervals
overlap: serial loads each take roughly 7.1–7.4 seconds, paired loads about
13.3–14.2 seconds each, and four-way loads about 25.5–26.2 seconds each. Thus
the public calls can run concurrently, while this workload scales only modestly.
These intervals do not identify the internal compiler lock, worker count or
resource responsible for the limited scaling.

Each process then runs 13 checked four-layer predictions, including three
warmups. All outputs are finite, repeat deterministically, have 0.051946
relative RMS against the FP32 oracle, and produce exactly the same final-output
SHA256 as serial preparation. Client lifetime peak footprints are 174–176 MB
for serial and 200–202 MB for four-way preparation. Maximum resident set sizes
are 113–118 MB and 295–297 MB respectively. These are different OS accounting
metrics; neither includes total compiler-service/driver memory, and they must
not be summed.

A separate fresh four-way preparation followed by tracing produces **52 ANE
predictions across 13 four-layer calls, with zero target GPU intervals**. Its
output matches the same serial reference. All four cache entries carry fully-
ANE/no-GPU compiler flags, consistent with that execution trace.

This demonstrates a modest preparation benefit from separate assets on the
M3. It does not measure the complete 59-asset, multiple-shape bundle, iPhone
behavior or any improvement in transcription latency. Production preparation
remains serial until a full-bundle correctness, placement and memory check
supports changing it. The implementation uses public APIs and no dedicated
thread or private compiler controls; Swift schedules the concurrent tasks.

Reports and output hashes are under `preparation-concurrency/` on the scratch
share; the driver is `benchmark_preparation_concurrency.py`.

### Preparation beyond four concurrent loads

The next probe prepares the same **16 fixed-shape encoder assets** in each
process, then executes the complete encoder three times. Final hidden states
and pooling outputs must exactly match the serial reference, including the
intermediate self-conditioning path. The first four layers also retain their
FP32-oracle check. Memory is sampled about once per second, separating the
preparation interval from subsequent validation. All completed cases match
the serial output SHA256
`146055bb3801121d448ed505929045280b79b92bc3e9627ba844998951cc220d`.

| Requested concurrency, default Swift executor | Actual maximum overlapping loads | Completed preparation times |
| --- | ---: | --- |
| 1 | 1 | 115.099 s; second run stopped by memory guard |
| 4 | 4 | 103.659, 101.774 s |
| 8 | 8 | 102.831, 100.861 s |
| 16 | **8** | 103.926, 101.477 s |

The sixteen-task case starts in two groups of eight, so it does **not** establish
sixteen-way Core AI scaling. This suggests an interaction with the width-limited
cooperative executor, not proof of an eight-request limit inside Core AI.
Almost all elapsed preparation is inside async `AIModel` initialization;
subsequent `loadFunction` calls take milliseconds. These timestamps do not
locate an internal blocking operation. The four/eight medians differ by only
0.870 seconds (0.85%). All completed preparations are at nominal thermal state.

Preparation-only client footprint grows from about 70 MB serial to 157–161 MB
at four and 246–249 MB at eight overlapping loads. Corresponding resident
peaks are 111 MB, 300–304 MB and 519–523 MB. Compiler-service RSS ranges from
1.87 GB early in the sweep to 4.41 GB in its last completed case; its baseline
also grows between processes. These are separate, nonadditive accounting
metrics. That retention prevents attributing all of a later service peak to
its concurrency setting.

The final serial repeat was stopped when compiler-service RSS exceeded the
sweep's starting value by 3 GiB (4.59 GB total at the stop). The system still
reported normal memory pressure, approximately 5.40 GB estimated available
memory, and **zero new swapouts or swap-use growth**. The partial run is excluded.
No system compiler service was terminated. Available memory here is
free+inactive+speculative pages, not guaranteed allocatable capacity; existing
swap use was about 2.83 GB before the sweep. The retained service's detailed
VM map is unavailable to the unprivileged process, so the reason for retention
is not established.

Raw reports, per-load timestamps, observed overlap, safety-stop record and
memory samples are in `preparation-scaling/` on the scratch share.

A shorter follow-up uses a public Swift `TaskExecutor` backed by a concurrent
Dispatch queue. The existing bounded task group still limits preparations.
After checking that post-stop system pressure remained normal with more than
5 GB estimated available, this follow-up runs just one 4/8/16 sequence, retaining
the existing pressure/swap/headroom guards and adding an absolute **6 GiB
compiler-RSS ceiling**. It does not retry the interrupted serial case or
terminate/restart the system compiler. Existing local source copies are
SHA256-verified before reuse, and every output is checked against the earlier
serial reference.

| Actual overlapping loads, Dispatch executor | Preparation time, one run | Preparation-only peak client footprint | Preparation-only peak client RSS |
| --- | ---: | ---: | ---: |
| 4 | **103.050 s** | **159 MB** | 274 MB |
| 8 | **103.063 s** | **252 MB** | 489 MB |
| 16 | **103.575 s** | **427 MB** | 888 MB |

This time all sixteen preparations begin within 0.472 seconds, and their
timestamps confirm **sixteen simultaneous outstanding loads**. Sixteen is
0.51% slower than four in this follow-up, while client footprint is 2.68 times
larger. It is a single controlled follow-up per setting, not a precise
estimate of a small performance difference. Together with the repeated
cooperative-executor results, it shows no useful throughput gain above four
for these encoder assets. It does not identify an internal compiler lock or
establish the best concurrency for other models.

All follow-up cases pass the full encoder output comparison and repeated
finite-output checks, at nominal thermal state. System pressure stays normal,
with **no new swapouts or swap-use growth**; estimated available memory never
falls below 4.41 GB. Compiler-service RSS reaches 5.34 GB across the follow-up,
including retained state from earlier work. Compression reaches 3.55 GB, up
from 2.59 GB during the first serial measurement; this session-wide change
cannot be assigned to one concurrency setting. Client footprint, client RSS,
compiler RSS and compression must not be added together as total model memory.

A fresh process subsequently reloads the sixteen-way-prepared cache in
**54.28 ms** and traces three complete encoder passes: **48 ANE predictions,
zero target GPU intervals**, and the same serial-reference output SHA256.
All sixteen cache entries carry fully-ANE/no-GPU compiler flags. The trace
run also remains at normal memory pressure with no new swapping. This cached
validation is separate from the cache-cleared preparation timings above.

The useful result is bounded parallelism, rather than maximizing outstanding
requests. Four remains the candidate for a later full-bundle test. This does
not change production's serial preparation, the approximately 22-second
transcription result, or its internal packaging. No 59-asset shared-shape or
iPhone preparation claim is made. Follow-up reports are in
`preparation-dispatch/`; the driver is `benchmark_preparation_scaling.py`.

Both preparation traces were archived on the scratch share and verified
file-by-file with SHA256 before local trace/XML removal. Cleanup then removed
**1,611,998,206 logical regular-file bytes** from the two local source-copy
directories and three diagnostic cache namespaces. Validated source bundles,
audio and production caches remain. Available local storage afterward is
about 49.6 GiB; logical removed bytes do not measure physical space reclaimed.

### Relative-position projection follow-up

The current encoder evaluates small relative-position projections inside each
four-window group. A first-layer probe moves those projections outside the
window loop, either keeping one projection per head (`hoisted`) or packing all
heads into one wider projection (`packed`). Both retain the exact attention
windows and match the original FP32 layer at **4.02e-7 relative RMS**.

| Layout | Clean median with both ANE variants only | Error against FP32 |
| --- | ---: | ---: |
| Existing window groups | **37.568 ms** | 0.0405696 |
| Hoisted per-head projections | 38.258 ms | 0.0405696 |

These are 29 measurements per case after first use, with order rotating each
iteration and 60 validated outputs in total. The rewrite is about 1.84% slower
in this comparison, so it is not exported into the production bundle.

The initial three-way comparison suggested a gain (40.425 versus 37.807 ms),
but always ran the existing layout directly after `packed`, which had failed
ANE compilation and fallen back to GPU (71.364 ms). The benefit disappeared
when GPU execution was removed and case order was balanced. These results do
not isolate the exact transition mechanism; the initial mixed-device timing
does not justify an ANE optimization claim.

A separate placement trace contains 30/30 ANE scopes for both existing and
hoisted layouts, with no GPU intervals in either. The hoisted scopes contain
31 ANE predictions; one extra event cannot be conclusively attributed because
the hardware table lacks a PID. Packed has zero contained ANE predictions and
485 target GPU intervals. Its compiler failure was also observed when isolated
in its own asset. Combining all three variants in one source asset initially
caused fallback for the control as well, so the final probe exports them
separately. This reinforces the value of keeping experimental graphs isolated.

The post-trace ANE-only run encountered a missing cached ANE program. Explicit
deletion of these two probe entries through the public cache API restored them;
preparation took 17.072 seconds and is excluded from the table. No shipping
runtime behavior changed for this diagnostic recovery.

Reports outside Git: `encoder-relative-probe/{manifest,results}.json` and
`encoder-relative-separate-probe/{manifest,results,ane-only-results,traced,placement,cache-audit}.json`.

## Earlier library baselines (September 25)

The runtime now lives in the standalone STTCoreAI Swift package; Lexeme imports
that package. Default Granite scheduling prefers ANE, while encoder GPU overlap
and encoder-plus-attention overlap are explicit experiments. Silero defaults to
Core AI CPU-only. The CLI supports arbitrary recording durations through bounded,
contiguous chunks of at most 60 seconds. Every input sample is retained.

For the current energy-based chunk boundaries (21 chunks), all three runs in each
row below produce the **identical complete transcript**, including after changing
attention tile size and graph scheduling:

| W8A16 editor execution | Three full-file times | Median |
| --- | --- | ---: |
| 512-key tiles; host readback and exact softmax merge | 44.476, 45.753, 45.532 s | 45.532 s |
| 1,024-key tiles; host readback | 41.523, 43.955, 44.243 s | 43.955 s |
| 1,024-key tiles; Core AI asynchronous graph chaining | 36.554, 35.156, 36.366 s | **36.366 s** |

The last row reduces latency by 20.1%, reaching 30.12 times real time. The
optimization keeps projected Q/K/V, attention outputs, and hidden states as
`InferenceFunction.AsyncValue` objects on a `ComputeStream`. When the complete
editor sequence fits one key/query tile, the 40 layers enqueue without repeated
Swift tensor materialization. Longer sequences retain the full-key tiled path.
This preserves all attention context. It does not fuse the three graphs in each
layer into one hardware program. The subsequent corrected-W8 full-file trace
described below verifies zero GPU intervals; preference alone is not that proof.

These timings include bounded WAV reads, boundary selection, features, both
networks, host work, and decoding, excluding preparation and one short warmup.
They are separate from the historical fixed-shape and longer-chunk results below.
The new attention graph has no model weights: increasing its tile size does not
duplicate the Granite weight download.

### Accuracy and mixed-device correctness

The current primary reference is the user's
[stt-bench-matrix transcript](https://github.com/coder543/stt-bench-matrix/blob/4689df1aec5dd0e96b223caf3a9a176675c10fa5/samples/jfk_rice_16k.txt),
using that revision's `bench/wer.py` normalization (2,219 reference words).
This supersedes the earlier Rice website word-distance comparisons. Current
energy-chunk results: FP16 53 errors (2.388%); original W8A16 ANE 93 (4.191%);
W8A16 encoder hybrid 70 (3.155%); encoder-plus-attention hybrid 72 (3.245%).
Single-recording WER is not a broad accuracy evaluation.

`BackendParity.swift` feeds identical real-speech inputs and identical exported
graphs to CPU, ANE and GPU. For all 16 W8 encoder layers and an attention tile,
each device's concurrently scheduled outputs exactly match its serial outputs.
The **original W8 export failed cross-device encoder parity**: its first encoder
layer has 0.604 relative RMS error against the CPU-executed quantized graph, versus
0.0105 for GPU. The corresponding FP16 ANE layer is 0.0404. Initial W8 diagnostic
boundaries locate the large increase inside the convolution module, after
attention. Preserving only depthwise weights in FP16 did not resolve it.
The exact compiler cause remains unknown; do not label that observed W8 quality
gap solely as an ordinary INT8 quantization tradeoff. Exposing convolution
intermediates as diagnostic graph outputs reduces the first-layer error to
0.0404 without changing weights or formulas, indicating a compilation/placement
sensitivity. Folding BatchNorm before export did not resolve it. Keeping only
the convolution module's output projection FP16 gives 0.04035 against CPU,
essentially the FP16 baseline. Across 16 layers this changes 16,777,216 weights
(less than 1% of the model), adding approximately 16.8 MB. Full-model quality and
placement of that targeted workaround have now been checked. The complete-file
workaround runs are 41.792, 36.512, and 36.320 seconds (median **36.512 s**), with
identical transcripts and **52 / 2,219 word errors (2.343%)**. This recovers the
measured quality gap versus FP16's 53 errors while retaining the scheduling gain.
All rows are single-recording evidence; the one-error difference is not a claim
that quantization improves recognition generally. Client lifetime peak physical
footprint is 1.867 GB and `proc_pid_rusage` V6 reports a 3.802 GB lifetime peak
neural footprint. Those are OS attribution counters, not a measured total-system
memory sum; peaks include loading and warmup.

With the same asynchronous editor path, FP16 clean times are 40.792, 44.534,
42.014 seconds (median **42.014 s**, 53 errors). Corrected W8A16 is 13.1% lower
latency in this comparison. FP16's reported lifetime peak neural footprint is
6.180 GB and client peak is 1.803 GB. Nominal thermal state was reported for both.
Corrected W8A16 encoder hybrid takes 36.965 seconds in one run and also scores
52 errors, though its transcript is not byte-identical. That does not demonstrate
a hybrid speed advantage over the 36.512-second ANE median. Its client peak rises
to 2.844 GB, while peak neural footprint stays 3.802 GB.

The corrected graph's identical-input check now covers all 16 encoder layers:
ANE relative RMS errors versus CPU range from 0.01855 to 0.04035; the 1,024-key
attention output is 0.00611. Serial-versus-concurrent outputs match exactly on
each backend for every tested output. These checks distinguish backend rounding
from scheduling errors; they do not imply bitwise equality across devices.

The full trace with corrected W8, 1,024-key asynchronous editor and CPU Silero
contains **4,612 ANE prediction intervals and zero target GPU intervals**.
Its 39.802-second recording scope includes 32.993 seconds of ANE prediction
intervals (82.89% interval coverage, **not arithmetic utilization**). Runtime
scopes cover 37.724 seconds, with 2.078 seconds outside them. There are 21 editor
stream scopes, totalling 11.527 seconds, and 2,140 CPU VAD calls totalling
0.652 seconds; none of those VAD calls contains ANE or GPU execution.
This traced timing is excluded from the clean three-run median. Artifact:
`sttcoreai-optimized-placement.json`; raw trace stays outside Git.

### Silero on CPU

The same pinned, stateful FP16 Core AI export processes all 34,229 VAD frames in
0.639 seconds on CPU-only, versus 5.151 seconds with ANE preference (one run each,
audio reads included, preparation excluded). The ANE-preferred trace also shows
GPU execution. No third-party native CPU dependency is necessary for this result.
Against the official FP32 JIT over the complete recording, CPU mean probability
error is 0.00112, maximum 0.0597; 18 frames cross the 0.5 threshold differently.
ANE preference gives mean 0.00149, maximum 0.0699, and 38 such disagreements.
These are numerical conversion checks, not labelled VAD accuracy measurements.

The initial policy that ranked already-low VAD probabilities degraded WER. It
was replaced with a speech veto: among non-speech windows, choose the lowest
energy boundary. With CPU Silero and the corrected W8 encoder, the full recording
has exactly the same boundaries and transcript as the energy-only baseline.

### Full-recording editor fusion

The 9.726-ms first-layer experiment has now been extended through all 40 editor
layers and the complete 1,095.320125-second JFK recording. Each editor layer uses
one fused graph instead of three chained graphs; the 40 layers remain separate
programs. Audio, 21 chunk boundaries, attention context, weights and quantization
match the corrected W8A16 baseline.

| Editor execution | Three full-file times | Median |
| --- | --- | ---: |
| Unfused, asynchronous; fresh comparison | 36.909, 36.786, 41.613 s | **36.909 s** |
| Fused, cached GPU fallback in two layers | 36.337, 34.170, 35.303 s | 35.303 s |
| Fused, rebuilt ANE specializations | 34.254, 33.644, 33.349 s | **33.644 s** |

The verified ANE version gives an **8.85% latency reduction**, or about
**32.56 times real time**. Every
complete transcript in both rows is byte-identical to the corrected baseline:
52 / 2,219 word errors (2.343%). Timings include the complete transcription path
but exclude loading and one 20-second warmup. Thermal state was nominal. All
runs, including the slower unfused third run, are retained; three sequential
runs per variant do not establish a precise confidence interval.

The fresh unfused process reports lifetime peak client/neural footprints of
1.991 / 3.665 GB, versus 1.532 / 3.428 GB for the final fused run. These are separate V6 OS
attribution counters including preparation/warmup, not total-system memory or
necessarily additive independent allocations.

The first loader retained both editor implementations, exhausted ANE resources,
and retried compilation. Its roughly five-minute failed preparation is **not a
clean cold-compilation measurement**. The runtime now retains only the active
editor implementation. A real 20s → 80s → 20s transition check verifies identical
short-output token IDs before/after switching; the 80-second context has 1,115
positions and matches the original unfused runtime's final token IDs. No audio
or attention context is removed. Consecutive long chunks retain their fallback
functions instead of reloading the fast path between chunks.

The first successful fused preparation took 20.000 seconds with a partially
populated compilation cache; the fresh unfused process took 12.320 seconds.
The later ANE run unexpectedly needed 159.635 seconds of preparation; the preceding
cached trace loaded in 3.731 seconds. Cache reuse has been inconsistent during
these experiments; its cause is not yet isolated. All read source assets from the NAS.
These numbers are not controlled local
cold-compilation comparisons, nor evidence that fusion doubles compile time.

The first fused trace had 395 GPU intervals (1.684 seconds), localized with a
serial per-layer trace to editor layers **36 and 37**. Deleting only those two
entries through `AIModelCache.default.deleteEntry` and re-specializing them,
without changing exported graphs or weights, eliminated GPU execution. This
supports a cached fallback following the initial resource-exhaustion incident;
the exact internal cache/placement mechanism is not established.

The rebuilt full trace has **2,756 ANE predictions and zero target GPU intervals**,
including exactly **840 editor predictions** (40 layers × 21 chunks). It takes
35.644 seconds with instrumentation, excluded from the clean median. Editor
scopes total **8.743 seconds**, versus 11.527 in the earlier unfused trace (about
24.2% less). Encoder scopes still take 19.825 seconds, projector 2.896 seconds,
CTC head 0.901 seconds and editor head 0.686 seconds. These are runtime scopes,
not disjoint CPU/accelerator cost estimates. The separate before/after traces
show placement and stage times; timing variation remains.

As an arithmetic cross-check, the editor executes about 68.55 trillion dense
matrix FLOPs across these 21 padded 1,024-position contexts: `21 * (2*S*P +
4*L*S*S*d)`, with `P=1,426,063,360`, `S=1024`, `L=40`, `d=2048` and a multiply-add
counted as two FLOPs. Dividing by its 8.743-second scope gives approximately
**7.84 TFLOP/s of dense-equivalent matrix throughput**, excluding normalization,
rotary, elementwise operations and the vocabulary head. This is a calculation
from shapes and measured time, not an ALU-counter measurement or a utilization
percentage; no unsupported comparison with marketing TOPS is implied.

**The original fallback packaging experiment:** a three-entrypoint layer containing fused,
projection and finish functions adds only about 34 KB to the roughly 35 MB
single-function source asset, but this W8 shared asset fails ANE-preferred loading
on the tested beta. The full benchmark therefore uses separate fallback assets,
duplicating about 1.43 GB of editor weights in its source bundle. This prototype
was kept apart from the distribution bundle and the packaging helper
rejects it. The on-demand runtime loader avoids retaining both implementations
at once; it does not solve duplicate download bytes.
An alternative export using one eager-quantized module shared by all three
entrypoints also exports successfully but fails ANE-preferred loading with the
same generic Core AI error. That remains a reproducible packaging experiment.

Artifacts outside Git: `sttcoreai-w8a16-fused-full.json`,
`sttcoreai-w8a16-fused-ane-full.json`, `sttcoreai-w8a16-unfused-recheck.json`,
`sttcoreai-fused-transitions.json`, `sttcoreai-fused-rebuilt-placement.json`.

### Fused-only packaging and capacity-aware chunking

The recording API now handles editor-capacity misses by splitting just the
offending chunk and retrying. It retains all PCM, ordered absolute sample ranges,
and the original recurrent VAD probabilities. Only a specific capacity error
triggers subdivision; numerical, IO, and cancellation failures propagate.
The normal chunk cap stays 60 seconds. No draft tokens or attention positions
are discarded. Direct chunk callers receive the capacity error.

This removes the need to ship the longer-context tiled editor alongside the
fused editor: the fused-only bundle has **59 graphs**, without duplicated editor
weights or a separate attention asset. The runtime loads only `main` for each
editor layer. The older fallback bundles remain diagnostic formats.
The regular-file distribution with CPU Silero has been materialized at
`release/granite-4.1-nar-w8a16-fused`, approximately **2.728 GB** before its small
provenance file. It contains no symlink dependencies on scratch experiments.
The release CLI transcribes the intact 20-second clip with this regular-file
bundle and CPU Silero, matching the padding benchmark's transcript exactly.
Both launches emit one segment covering all 320,000 samples. The cached relaunch
takes **3.512 seconds for the entire CLI process**, including launch, preparation,
audio decoding, VAD, transcription and unload. This is not an inference-only time.
The first launch takes approximately **486 seconds** from output-file creation
to transcript write, measured by file timestamps. It includes first preparation
of the whole model in this application's cache and NAS reads; compiler progress
was observed. It is not a controlled device-cold compilation benchmark, but it
establishes a substantial first-use delay that editor-only timings omit.

Validation after these changes: 22 model-free Swift package tests, 32 targeted
Lexeme tests across three suites, a release CLI build, Python syntax checks,
the full-recording tests below, and the packaged CLI check. No simulator,
iPhone inference, or desktop UI automation was run.

Three complete JFK runs with the fused-only bundle took **33.044, 33.335, and
34.515 seconds** (median **33.335 seconds**). All 21 boundaries and complete
transcripts match the earlier fused result exactly: **52 / 2,219 word errors**.
Every run consumed all **17,525,122** input samples and needed **zero** capacity
retries. Graph weights and shapes are unchanged from the verified ANE trace.

A deliberate **512-position admission limit on the same 1,024-position graphs**
exercises overflow handling on the intact full recording. It caused 23 retries
and 44 final chunks, preserved every sample, and took 71.479 seconds. The extra
encoder work and unchanged 1,024-position padding make this a correctness stress
test, **not a smaller-shape performance measurement**. It scores **49 / 2,219
errors**; this single recording does not establish that more splitting improves
accuracy. Chunk boundaries can change recognition even with complete PCM coverage.
The retry policy tries the entire remaining audio before introducing another
boundary. The artificial admission limit is not the default.

At 60 seconds, 600 acoustic positions leave room for 211 CTC draft tokens in a
1,024-position editor: `600 + 2*211 + 1 = 1023`. That is a graph budget for that
duration, not a model-wide 211-token limit. The measured 20-second JFK input
contains 200 acoustic positions and 42 draft tokens, requiring only **285**
positions. Larger capacities and padding are separate measured experiments.

### Controlled padding experiment on the 20-second JFK clip

The same entire waveform is transcribed with four editor capacities. All
encoder, projector and vocabulary-head assets are shared unchanged; all variants
have the same W8A16 weights and retain the full 285-position valid context.
Only editor padding changes. This isolates editor padding: the encoder already
uses reusable tiles, and this experiment does not change their size.

| Editor capacity | Approximate duration at this clip's token rate | Complete transcription median | First editor layer median |
| ---: | ---: | ---: | ---: |
| 288 | 20 s | **755.459 ms** | 2.508 ms |
| 448 | 30 s | **816.278 ms** | 3.750 ms |
| 576 | 40 s | **846.721 ms** | 4.740 ms |
| 1,024 | Current production graph | **1,014.593 ms** | 9.596 ms |

The approximate durations describe only this fixture's observed token rate;
they are not guaranteed audio-duration capacities. In particular, 288 positions
leave very little headroom beyond this clip's 285 valid positions. No silence
is appended to the waveform and no chunk boundaries are changed.

Each complete-model row combines two blocks of ten runs in forward/reverse
capacity order, with one warmup per block. **All 80 transcripts are byte-identical**;
all runs have one chunk, zero capacity retries, and nominal thermal state.
The 30/40-second-equivalent editor capacities cost **8.05% / 12.08% more latency**
than the tight fit. Compared with the current 1,024-position graph, fitting the
editor reduces complete-transcription latency by **25.54%**, a **1.343× speedup**.
The smaller total-pipeline gain reflects unchanged encoder and other costs.

The separately instrumented 288-position transcription has **84 ANE predictions
and zero GPU intervals**, including all 40 editor layers. Instrumentation timing
is excluded from the clean medians. Compiler cache manifests for the 288/448
editor layers also declare no GPU activity; these metadata claims alone are not
hardware utilization measurements. The 1,024-position full-recording trace is
documented above.

A **1,536-position first-layer graph** also passes the numerical oracle, taking
**16.685 ms** versus 9.596 ms at 1,024. Its dense matrix work grows by about 1.58×
and measured latency by 1.74×. This is a single-layer capacity experiment, not a
full-model 1,536-position benchmark. Increasing the fused limit is possible at
this scale, but more padding and quadratic attention cost are not free.
Its separate trace records **291 predictions, all with ANE execution and zero
GPU intervals**. An initial cached load failed with an opaque Core AI error;
deleting that entry through the public cache API and reloading succeeded. The
underlying cause is unknown, and the rebuild timing is not in the clean median.

All five first-layer shapes have 0.002858 relative RMS error versus the FP32
reauthor on the same valid inputs. Their source dense matrix rates are about
8.46, 8.96, 9.24, 8.50, and 7.72 TFLOP/s respectively. At 1,024 positions, counting
only the 285 useful positions instead of all padded positions gives about
**2.19 TFLOP/s**. Higher padded-work throughput does not imply higher useful
transcription efficiency or directly measure ALU occupancy.

**Preparation and storage remain separate costs.** First-block preparation took
159.033, 178.262, 234.368, and 241.375 seconds in increasing-capacity order.
The immediately repeated 1,024-position model loaded in **0.586 seconds**;
switching back to the other shapes caused preparation of 252.779, 182.177,
and 111.763 seconds. The cause of this cache behavior is not established. These
are observed process preparation times with NAS source assets and existing
driver caches, not controlled device-cold compilation measurements.
Each separately exported editor shape adds roughly **1.43 GB** to this benchmark
process's Core AI cache. These separate-file numbers do not establish the cost
of shared-weight functions. The public API experiment below now verifies
source/cache weight sharing for four shapes in one real W8A16 editor layer.

These are **experiments only**. The production bundle retains one validated
1,024-position shape. Export scripts, measurements and transcripts remain
reproducible. Cleanup removed **4.184 GB** of extra source graphs from the NAS
and **2.863 GB** of remaining public native-benchmark cache entries locally;
the third shape's cache was already absent. Each experiment retains its first
layer, tensor fixtures and reports, and is marked as a partial diagnostic rather
than a complete transcription bundle. `padding-sweep/cleanup.json` records the
exact byte counts. No user audio or production model was removed.

Artifacts outside Git: `padding-sweep/end-to-end/summary.json`, the eight complete
run reports, per-shape `calibration.json`, and `padding-sweep/288/placement.json`.

### Local FP16 compute calibration

An independent public-Core-AI harness measures dense 1×1 FP16 convolution chains,
with 512 channels, full dense orthogonal weights, and nonzero random inputs.
Orthogonal weights keep deep-chain activations finite. The independent Torch
FP32 oracle uses exactly the FP16-rounded weights. Every completed prediction
must either bit-match a validated output or pass a new finite/oracle check.
Compilation and three warmups are excluded. Each case runs for at least five
seconds; thermal state remains nominal.

| Chain | Matrix work per call | Prediction median | Dense FP16 rate | Five-second rate including readback/validation |
| --- | ---: | ---: | ---: | ---: |
| 128 layers, 64×64 spatial | 274.878 GFLOPs | 15.934 ms | **17.25 TFLOP/s** | **16.76 TFLOP/s** |
| 64 layers, 64×64 spatial | 137.439 GFLOPs | 8.262 ms | 16.63 TFLOP/s | 15.93 TFLOP/s |
| 64 layers, 32×32 spatial | 34.360 GFLOPs | 2.271 ms | 15.13 TFLOP/s | 13.76 TFLOP/s |

The largest case validates 308 calls including warmups, with worst relative RMS
error **0.01405** versus its FP32 oracle. Its median including output readback is
17.01 TFLOP/s. The two smaller cases validate 583 and 2,006 calls, with relative
RMS errors of about 0.00912. Work is counted as `2*C*C*H*W*depth`, two operations
per multiply-add. These rates describe these graphs and this API path; they do
not establish an exact physical hardware maximum.
The separately instrumented largest chain records **301 predictions, all with
ANE execution and zero GPU intervals**. The traced run is excluded from the
clean timing table.

This local result broadly corroborates an 18–19 TFLOP/s working scale, without
assuming a 2× INT8 arithmetic advantage. Using the quoted **18.6 TFLOP/s**
provisional reference, the earlier full-recording editor's **7.84 TFLOP/s** is
about **42%**. Using the locally demonstrated 17.25 rate gives about **45%**.
Both ratios count padded dense work and include runtime overhead; neither is
an ALU occupancy measurement. For the 20-second first-layer test at capacity
1,024, counting only valid positions instead gives about **12% of 18.6 TFLOP/s**.
The lower efficiency can include memory traffic, non-matrix operators, layout
costs and scheduling. Padding reduction measurably improves useful work without
requiring a claim that the remaining hardware is idle.

For context, [Hoxton's own M3 measurements](https://www.hoxtonmacs.co.uk/blogs/news/your-mac-has-a-hidden-ai-chip-developers-are-finally-unlocking-it)
report about 18.59 FP16 TFLOP/s using a different private-API harness.
This local test uses public Core AI, validated finite outputs and separately
reported readback/validation costs. The harnesses are not a controlled API
comparison. [Apple's transformer guidance](https://machinelearning.apple.com/research/neural-engine-transformers)
also documents how sequence length, weight reuse and layout affect performance.

Artifacts outside Git: `compute-reference/d128-s64/calibration.json`,
`compute-reference/d64-s64/calibration.json`, and
`compute-reference/d64-s32/calibration.json`.

### Public API runtime shape experiment

[The API investigation](COREAI_APIS.md) found no public Swift graph-construction
or raw ANE kernel-dispatch API, but **a dynamic `.aimodel` can specialize its
execution for runtime input shapes on ANE**. This is tested on the actual first
fused W8A16 Granite editor layer, not inferred from accepting dynamic NDArrays.
All lengths share one source weight asset and one loaded function handle.

The real 285-position context passes completely unpadded, alternating with
288/448/576/1,024-position inputs. All 150 traced predictions pass the FP32 oracle
at relative RMS error **0.00285849**, with **150 ANE predictions**. There are also
150 small target GPU intervals (3.55 ms in total); their exact operation is not
established. Setting `expectFrequentReshapes = true` was tested on the smaller
convolution probe and changed that probe from ANE to GPU, so it is not assumed
to be an ANE optimization.

The same W8A16 Granite layer also works with **four enumerated static functions
inside one asset**. All 120 traced predictions pass with **120 ANE predictions
and zero GPU intervals**. The source grows from **35,785,610 to 35,846,529 bytes**,
only **60,919 bytes**. Its inspected public cache is about 35.95 MB with one
shared weight payload. This does not count private driver caches or resident
memory. These successful same-operation/different-shape functions are distinct
from the earlier failing mixed fused/project/finish packaging experiment.

One untraced alternating block per variant gives these layer-only medians after
excluding the first call of each shape (29 remaining calls per shape):

| Positions | Dynamic function | Enumerated static function |
| ---: | ---: | ---: |
| 285, no padding | 3.529 ms | Not tested |
| 288 | 2.982 ms | 2.513 ms |
| 448 | 4.172 ms | 3.674 ms |
| 576 | 5.239 ms | 4.671 ms |
| 1,024 | 10.034 ms | 9.482 ms |

Removing the last three padding positions is slower in this test. Shape/layout
alignment and runtime overhead matter as well as useful arithmetic. These are
one-layer results; the earlier 80-run complete-transcription padding experiment
remains the evidence for the end-to-end gain.

**Dynamic first use is a material cost.** The first traced process took about
0.97–1.32 seconds on first use of each of four shapes. A later untraced process,
with driver caches already exercised, still took **157–223 ms** for its first
call of each shape, versus **7–12 ms** for the enumerated functions. Its initial
model load was 314 ms versus 128 ms. The latter static loads were cached; this
is not a controlled cold-compilation comparison. Do not multiply these results
into a promised whole-model startup time. Unbounded new lengths could make
first-use work expensive even when steady-state ANE execution is fast.

Both routes use public APIs. A small set of shared-weight static functions is
the stronger measured candidate here, while dynamic specialization establishes
that a single shape-flexible source asset can reach ANE. Neither experiment
changes production, which retains the validated 1,024-position shape. Public
ahead-of-time compilation is another unmeasured option for reducing preparation.

Artifacts outside Git: `public-shape-probe/granite/{exact-clean,enumerated-clean,
timing-summary,cache-audit}.json`, corresponding traced reports and placement
summaries. Scripts and constraints are documented in [COREAI_APIS](COREAI_APIS.md).

### Remaining optimization work

Confidence that the inexpensive optimizations are exhausted is **low**. The
graph-chaining result above is direct evidence of remaining host overhead.
A first-layer fusion microbenchmark now gives 13.485 ms with host materialization,
12.520 ms with asynchronous chaining, and **9.726 ms as one fused graph**: 22.3%
less time than the chained variant. These are 20 alternating measurements after
three warmups, using real-speech embeddings padded to 1,024 positions. All three
have the same 0.005756 relative RMS error versus the CPU-executed quantized fused
graph; chained and host outputs match exactly. This is not an isolated
dispatch-cost measurement: the fused graph also omits unused softmax-merge
statistics. The full-model comparison above shows why the layer's 22.3% gain
should not be extrapolated to the entire pipeline. The fused-only distribution
now retains arbitrary recording lengths through capacity-aware chunking,
without duplicated fallback weights.

Larger encoder tiles and smaller padding capacities remain candidates. The
[ANE architecture study](https://arxiv.org/abs/2606.22283) and
[ANEForge paper](https://arxiv.org/abs/2606.17090) describe reverse-engineered
dispatch, memory and fusion behavior; their M1/M5 measurements are not M3 results.
The standalone `ane_telemetry.m` probe discovers engine energy and bandwidth-histogram
channels via IOReport on this M3 without privileges. Bandwidth histograms change
during the actual full transcription; the exposed energy channel remains zero
and is **not a valid energy measurement** on this system. These private, read-only
telemetry APIs remain outside the shipping library. Histogram bin semantics and
saturation still need calibration; none is an ALU-utilization percentage.
During 39.048 seconds fully contained in that trace's recording scope, 48.2% of
the `AF BW / ANE0 RD+WR` histogram events land in the top `32GB/s`-labelled bin;
the corresponding `DCS BW` fraction is 11.8%. These capped, differently routed
histograms must not be added or converted into an exact DRAM-bandwidth estimate.

## Earlier full JFK experiments

The supplied `jfk_rice_16k.wav` contains **1,095.320125 seconds (18:15.32)**,
mono 16 kHz PCM. SHA256:
`4c75c2e9e8beaf7140f5d6dc496f36def3d1084a10f7b363482d0bcbc675ce2b`.
iPhone inference testing is deferred.

The best FP16 result among the tested pause policies transcribes the complete
file in **49.488 s**; W8A16 with the same boundaries takes **45.072 s** but has
more word differences. These are experimental segmented runs. A single editor
context over the entire recording fails quality in both the ANE and source-editor
checks below. Lexeme now uses the library’s bounded 60-second policy; current results are reported above.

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
The Core AI graphs in this historical comparison use fixed 1,200-frame/512-editor-position capacities.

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
