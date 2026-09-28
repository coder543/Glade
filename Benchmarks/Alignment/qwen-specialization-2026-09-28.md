# Qwen3 ForcedAligner specialization experiments

These experiments target initial preparation while preserving warmed alignment
speed, input audio, supplied words, causal context, and timestamp semantics.
The model is W8A16, with FP16 activations and the existing timestamp head.
The selected export and updated model card were published after qualification
and explicit user authorization on September 28, 2026.

## Mac measurements

Hardware: M3 MacBook Air, 16 GB, macOS build `26A428`. Preparation loads assets
sequentially. Runtime is the median of three or five measured passes after a
complete warmup, excluding preparation and file I/O.

The public workload is the 1,095.3-second **“We choose to go to the Moon”** speech:
the identical supplied transcript and 36 contiguous segments, each at most
35 seconds. Alignment alone is measured, not speech recognition. The original
plan selects 512 positions three times and 1024 positions 33 times.

| Text export | First observed preparation | Full-recording alignment | RTFx |
|---|---:|---:|---:|
| Original: 512/1024/1536, four layers per asset | 13:13 | 7.28 s | 150.4× |
| 512/1536, four layers | 9:40 | 11.12 s | 98.5× |
| 512/1024, four layers | 8:32 | 7.97 s | 137.5× |
| 1024, four layers | 7:57 | 7.68 s | 142.7× |
| 1024, seven layers | 7:17 | 7.51 s | 145.8× |
| 512/1024/1536, four layers, batched Q/K normalization | 8:27 | 7.54 s | 145.3× |
| 512/1024/1536, seven layers, batched Q/K normalization | 8:42 | 8.20 s | 133.6× |

The selected replacement candidate keeps the original four-layer grouping and
all three dense shapes, with batched Q/K normalization. It reduces observed
preparation by 36% with a 3.5% warmed runtime increase on this workload. Combining
normalization batching with seven-layer groups was worse on both measurements.

Every completed variant produced the same 4,448 raw timestamp classes across
every measured repetition. This agreement is against the previously qualified
native export; it does not establish new independent human-boundary accuracy.

Removing 1024 materially increases padding and hurts recording throughput.
Removing 1536 reduces preparation, but that shape is unused only by this
particular plan. Inputs with 1025–1536 positions then use cached prefill, which
can be slower. Do not apply that conclusion to every recognizer's chunk policy.

Batched normalization normalizes the independent Q/K heads together rather than
authoring a separate normalization for each head. The mathematical operation is
unchanged. Keeping the sequence dimension inferred in the reshape is necessary
when reusing one quantized module across multiple entrypoint lengths.

The seven-layer single-shape and four-layer batched-normalization exports also
match all 1,228 raw classes on a separate 238.6-second long-context check with
5,151 valid positions. Their alignment medians are 6.89 and 6.91 seconds,
respectively, versus 6.79 seconds for the original export.

## Measurement limits

- Preparation is **first observed**, not a proven fully cold system-cache test.
  Related graph experiments preceded these runs. The original preparation was
  measured the previous day; its runtime was refreshed in this session.
- Several existing cache entries failed to load with
  `Foundation._GenericObjCError.nilError`. The runtime deleted the affected entry
  through the public Core AI API and retried. The refreshed original bundle's
  680.6-second recovery is not used as its initial-specialization result. The
  underlying reason for those cache failures is not established.
- Configurations ran sequentially in separate processes, not as randomized
  paired trials. Small differences should not be interpreted as precise causal
  effects of one shape or grouping decision.
- The first 512/1536 preparation trial accidentally paired short audio with a
  full transcript. Only its preparation time is retained; the table's inference
  and agreement measurements use the correctly paired complete-recording plan.
- Client footprint excludes compiler-service and external driver allocations.
  Compiler cache placement flags are claims, distinct from hardware traces.

## iPhone qualification

The selected four-layer batched-normalization export was installed and verified
on iPhone 15 Pro Max, iOS 27.0 build `24A437`, architecture `h16p`. The harness
uses a Release build and disables automatic screen sleep during the run.
All recorded preparation and inference intervals remained in the foreground.

First observed preparation took **674.78 seconds (11:15)**. That compilation
left the device in a serious thermal state; the following 10.19-second median
is retained only as a diagnostic. After cooling, a separate process loaded the
cached model in **0.579 seconds** and ran all three measured passes at nominal
thermal state:

| Alignment workload | Warm median | RTFx | Repetitions |
| --- | ---: | ---: | ---: |
| 20-second Moon-speech excerpt | 0.1247 s | 160.4× | 5 |
| Complete 1,095.3-second Moon speech | 9.1733 s | 119.4× | 3 |

The short run's cached load took 0.081 seconds. Every short and full result
matched the Mac's supplied input plan, raw timestamp classes and repaired word
times exactly. The full recording had 4,448 classes per repetition. Its sampled
runtime client footprint peaked at 1.48 GB; this excludes external driver and
compiler allocations. The short run was at fair thermal state; its timing is
not a nominal-temperature peak-performance claim.

A separate hardware trace exercised dense capacities 512, 1024 and 1536 plus
cached prefill across a 5,151-position input. All **204 graph calls** contained
ANE prediction activity, with **zero target-process GPU intervals**. All 1,622
timestamp classes and repaired word times matched the Mac. The complete recording
scope and expected per-stage call counts were checked, not just the presence
of ANE activity somewhere in the trace. Placement does not measure ALU utilization.

Details are in [the phone report](qwen-iphone-2026-09-28.json). This qualifies
the candidate's phone execution and native-port agreement; it is not a new
human-boundary accuracy study or a paired phone comparison against the original
export's initial preparation.

## Offline compilation and cache portability

Six completed text-stage AoT probes failed offline ANE compilation, including
the selected graph for M3 and A17 Pro, the original normalization graph, and
single-entrypoint dense and cached controls. Successful tool exit codes produced
fallback artifacts without offline ANE regions. No client load-time benefit
has been established for these outputs.

Public cache APIs support preparation, persistence, lookup, deletion, bookmarks
and same-device App Group sharing. The inspected SDK exposes no portable cache
export/import mechanism. See [the AoT and cache findings](../AOT.md) and
[compiler evidence](qwen-aot-2026-09-28.json).

Detailed timings, input-plan hashes, model hashes, memory, thermal states and
agreement counts are in [the aggregate JSON](qwen-specialization-2026-09-28.json).
Raw phone reports, the hardware trace, and the checked staging package are
archived outside Git under
`/Volumes/aiscratch/sttcoreai/experiments/qwen-aligner/qualification-2026-09-28`.
The [publication record](../../Models/PENDING_UPLOADS.md) records the selected
bundle and model-card publication.
