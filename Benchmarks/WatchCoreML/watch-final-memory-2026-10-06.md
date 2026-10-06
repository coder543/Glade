# Watch final-processing memory — October 6, 2026

A retrieved watchOS jetsam report confirms that LexemeWatch was killed in the
foreground at its **300 MiB client footprint limit**. It does not identify which
processing stage was active, and does not establish simultaneous speech and
title inference. Separate neural attribution is outside this client limit.

Both Watch speech runtimes previously released their Core ML handles on full
`unload()` while retaining the CPU decoder weights until the runtime wrapper
was destroyed. Full unload now releases those weights explicitly; streaming
`suspend()` still retains the predictor/state needed to continue. Later
preparation reconstructs the released decoder from its original bundle.

SwiftLlamaCPP's Watch prefill batch and microbatch caps are reduced from 512 to
128. The title model, 1,024-token context, F16 KV, required tool grammar and
sampling settings remain unchanged.

## Physical Watch check

Release benchmark on Apple Watch Ultra 4, watchOS 27.0.1 (24R365), CPU/Accelerate
LLM backend, two CPU threads. The run completed in uninterrupted foreground,
with nominal thermals at both ends. It reads the existing shared model files
without replacing or removing any installed models.

The resource-release control constructs the actual Nemotron streaming and
Parakeet final runtime wrappers, then calls full unload. Both wrappers remain
alive throughout subsequent title measurements. This control loads their CPU
decoders; it **does not load or run their Core ML graphs**.

| Resource-release observation | Client footprint |
| --- | ---: |
| Before constructing speech wrappers | 38.8 MiB |
| With both CPU decoders loaded | 104.9 MiB |
| After explicit unload, wrappers still alive | 39.1 MiB |
| Released by full unload | **65.8 MiB** |

The subsequent title/prefill/decode workload also retains a deliberately touched
**32 MiB client allocation** as a stress control. Lifetime client peak is
**287.5 MiB**; the largest sampled client footprint is 283.8 MiB. Neural ledgers
remain zero. These figures include the reserve and the benchmark host; they are
not a measurement of LexemeWatch's complete microphone-to-title pipeline.

| Prefill/decode workload | Median throughput |
| --- | ---: |
| 128-token prefill | 229.3 tok/s |
| 512-token prefill | 222.2 tok/s |
| 960-token prefill | 218.7 tok/s |
| 10-token fixed decode | 55.1 tok/s |
| 64-token fixed decode | 54.6 tok/s |

All four production title checks return exactly one valid required tool call,
with no ordinary text response:

| Functional input | Title | Total title latency |
| --- | --- | ---: |
| Release-planning note | Release Schedule Review | 1.51 s |
| Travel note | Kyoto Trip | 1.19 s |
| Short public speech excerpt | Moon Decade Goal | 1.27 s |
| Opening of “We choose to go to the Moon” | Progress and Change | 5.10 s |

The long title input contains 839 transcript tokens / 959 complete prompt tokens.
The per-title runtime reports batch/microbatch 128/128, 8.51 MiB compute buffers
and 12.08 MiB context buffers. Its model-buffer accounting is 411.2 MiB, which
includes mapped and CPU-repacked weight storage; it is **not physical residency**.
The preceding standalone run used a different title workload, so its 276.7 MiB
peak is not a matched comparison against this reserved-memory stress run.

## KV budget

The GGUF has six attention layers with eight KV heads and head width 64. At
1,024 positions, F16 K+V requires:

`2 × 6 × 8 × 64 × 1024 × 2 bytes = 12 MiB`.

Q8_0's 34-byte blocks per 32 elements would require 6.375 MiB, saving 5.625 MiB,
excluding recurrent state and alignment overhead. Q8 KV was not enabled or
qualified. Explicit speech-weight release saves substantially more memory.

## Regression coverage and installation

Two model-free STTCoreAI tests verify full decoder release/reload and streaming
suspend/state retention. The complete 97-test suite passes. The 25 SwiftLlamaCPP,
507 Lexeme macOS, and 116 Compendium macOS checks also pass; native XCFramework
slices and iOS/Watch Release consumers build successfully.

The installed Watch Release app includes explicit CPU-weight release, the
128-token prefill cap, and a bounded app-private final-processing phase/memory
report. It contains no audio or transcript content. The phase of the original
kill remains unknown; a recurrence now leaves its last phase and memory sample.

The 75 Watch model-free tests additionally cover cancelling transcription and
titling, preserving preview/audio, draining a late model callback, queued-note
isolation, durable cancellation across relaunch, and explicit retry. These
tests use fake speech/title providers; they do not establish a full real-model
app handoff measurement.

Retained raw evidence, commands, source hashes, tests and install receipts:

`/Volumes/aiscratch/sttcoreai-work/experiments/watch-final-memory-2026-10-06/`.

The crash evidence and benchmark JSON remain outside Git. No commits, pushes
or model uploads were performed for this change.
