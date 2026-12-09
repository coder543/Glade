# Native Swift memory and phase switching

October 8, 2026; 16 GB M3 MacBook Air, macOS 27.0.1. These are unpublished
experiments using Swift MLX for the language model and Core AI for the codec.

## Weight inventory

The language model's exact runtime arrays occupy 5,036,571,136 bytes (4.69 GiB):

| Component | GiB |
| --- | ---: |
| Transformer blocks and final norm | 3.639 |
| Text embedding | 0.334 |
| Text output head | 0.334 |
| Audio embeddings | 0.250 |
| Audio heads | 0.133 |

The small control head adds 4,608 bytes. The full text head is used outside the
audio-generation portion of the sequence; the two-row control head handles its
restricted control vocabulary during audio generation.

In the original copied-weight phase probe, four short prompts add 0.281 GiB of
KV arrays and 0.068 GiB of shared prompt cache. The Core AI codec's neural
allocations add 1.811 GiB after execution. Codec unload releases those neural
allocations within 100 ms in this measurement; cached reload takes 181 ms.
These measurements explain most of the earlier roughly 8 GiB application peak.

## File-backed language weights

The original MLX safetensors path allocates buffers and reads their contents.
Native loading additionally fuses projections and applies range scaling.
The mapped export stores the exact fused runtime arrays with 16 KiB alignment,
adding 1.72 MiB of padding. It uses no additional quantization.

The loader uses read-only shared file mappings and the public Swift MLX
pointer-backed array initializer. MLX wraps these in no-copy Metal buffers.
The small GPU test passes, and the complete mapped model matches the copied
loader's hidden-state check. Clean mapped pages can remain in the system file
cache after the model's buffers are released.

Task physical footprint excludes clean file-backed pages. During active decoding,
`mincore` reported the complete 4.69 GiB weight file resident. The much smaller
task ledger is therefore **not** the model's total physical memory use. Likewise,
MLX's active allocation count reports logical buffer size, not physical residency.

An initial writable private mapping also passed numerical checks, but its file
residency and task-accounting measurements were harder to reconcile. The current
read-only shared mapping makes the intended immutable file backing explicit.

## Pausing generation to render audio

Four unequal input lengths deliberately make later chunks finish first. Completed
chunks wait as codec tokens until the earliest outstanding source chunk finishes.
Both runs below delivered chunks in source order and produced **byte-identical
WAV files for all four chunks**, totaling 99.44 seconds. Saving and restoring KV,
prompt state and the random generator preserved the complete output.

| Policy | Synthesis | RTFx | First audio |
| --- | ---: | ---: | ---: |
| Keep mapped transformer; load codec one group at a time | 74.03 s | 1.34× | 17.47 s |
| Release mapped transformer; load complete codec for each rendering phase | 80.63 s | 1.23× | 18.14 s |

These are single runs with different codec-residency policies, rather than an
isolated measurement of mapping overhead. System compression/decompression
activity was present. Neither run caused new system swap-outs, but existing
swapped pages were read. They establish correctness and practical feasibility;
they do not establish the best batch size or a definitive throughput tradeoff.

In the release run, the first rendering phase saved two unfinished lanes and
released 4.69 GiB of logical weight buffers. Remapping took **14 ms**, followed by
**241 ms** to reach the first resumed language step, including deferred work.
The second phase finished all remaining chunks and required no reload. Warm
mapping times do not predict a cold load from storage.

The codec-only 20.48-second control used identical input codes:

| Codec residency | Rendering | RTFx | Peak task + neural ledger |
| --- | ---: | ---: | ---: |
| All groups resident | 0.906 s | 22.60× | 2.37 GiB |
| All groups during rendering | 0.966 s | 21.21× | 2.43 GiB |
| One group at a time | 1.302 s | 15.73× | 0.55 GiB |

All three codec outputs were byte-identical. These peaks include no language
model and should not be confused with whole-synthesis memory.

## Concurrent GPU generation and ANE rendering

The resident path also supports one codec job concurrently with language
generation. Waveforms still arrive in source order by default. A bounded reorder
buffer and queued-code admission limit prevent unconstrained output accumulation.
The worker is cancelled and joined before returning on cancellation or error.

A paired four-lane test used four copies of the 180-word reference, the same
voice and seed, and a 2,000-position cap. Both policies hit that cap on source
unit 2 and regenerated it as two smaller pieces. The resulting five WAV files
were **byte-identical**, totaling 266.56 seconds. Callback WAV writes are included
in these synthesis timings.

| Rendering | Synthesis | RTFx | First audio | Language steps | Codec jobs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial, both models resident | 202.44 s | 1.32× | 79.85 s | 180.31 s | 12.81 s |
| Concurrent, both models resident | 200.41 s | 1.33× | 83.30 s | 187.85 s | 17.25 s |

Language steps overlapped codec jobs for 14.93 seconds, but each stage became
slower. Shared resource contention is a plausible explanation, not a hardware
bandwidth measurement. A later completed chunk occupied the codec before the
earliest chunk was ready, increasing first-audio latency. The approximately 1%
overall difference from this single pair does not establish a throughput win.
Overlap remains opt-in. Both modes expose the same ordered API; explicit phase
switching remains available when simultaneous model residency is undesirable.

The peak task/neural ledger was 3.34 GiB serial and 3.45 GiB concurrent, excluding
clean mapped weights. Both additionally held the 4.69 GiB mapped language file.
No new system swap-outs occurred, although compression activity remained.
The generation-cap case requires separate speech/recovery qualification and is
not evidence of a codec scheduling failure.

## Batching measurements affected by pressure

The initial end-to-end short-input sweep measured 1.06×, 1.75×, 2.09× and 2.20×
at one, two, four and eight active streams. It used copied weights and a resident
codec. System swap usage grew from 2.83 to 4.17 GB, and the sixteen-stream run was
cancelled. Those numbers are provisional and cannot establish a batch-size limit.
Further scaling measurements should keep the codec unloaded during generation
and record compression, paging and total weight residency alongside task memory.

Raw measurements, generated audio and checkpoint copies are retained on
private scratch storage. The [Swift interface](../../Models/MOSS/Swift.md) documents the mapped
export, residency policies and ordered streaming callbacks.
