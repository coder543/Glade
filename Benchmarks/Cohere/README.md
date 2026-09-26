# Cohere Transcribe on Core AI

M3 MacBook Air, 16 GB, macOS 27 build 26A428, Xcode 27. Model authoring uses
coreai-torch 0.4.2 and Torch 2.9; the independent reference uses Transformers
5.16.0 with SDPA. All measurements are explicitly invoked, sequential runs.

The audio is JFK's “We choose to go to the Moon” speech. The full recording
is 18 minutes 15 seconds (17,525,122 samples at 16 kHz).
SHA-256: `4c75c2e9e8beaf7140f5d6dc496f36def3d1084a10f7b363482d0bcbc675ce2b`.
All full-file runtimes use the **same 36 contiguous, quiet-boundary chunks**,
no longer than 35 seconds, with English language hints and no dropped audio.
The reference text and primary normalization are pinned to stt-bench-matrix
revision `4689df1aec5dd0e96b223caf3a9a176675c10fa5`.

## Matched baseline and accuracy

The C++ benchmark links the exact `CTranscribe.framework` shipped in Lexeme's
local package. It uses Metal, four CPU threads, Q8_0 weights, one full warmup,
then three measured passes. Q8_0 source:
`handy-computer/cohere-transcribe-03-2026-gguf`, revision
`ab667acedcb5d8d56837ef3ed3568c3ad50dde47`.

The Core AI encoder is W8A16 with relative-position and sensitive convolution
output weights retained in FP16. The graph decoder is W8A16. CPU comparison
decoding uses FP32. Original checkpoint:
`CohereLabs/cohere-transcribe-03-2026`, revision
`76b8b23e8607f35f0265a23d481b338fb0e26aea`.

| Full JFK configuration | Warm median | Notes |
| --- | ---: | --- |
| Lexeme transcribe.cpp Q8_0 / Metal | 45.103 s | 44.007, 45.103, 46.450 s |
| Core AI encoder + FP32 CPU decoder, batch 8 | 23.539 s | Decoder accounts for about 16.8 s |
| ANE encoder + W8A16 decoder, fixed 256 cache, batch 8 | 13.996 s | About 2.95 GB combined peak |
| Same, decoder batch 32 | 13.172 s | Two runs; about 4.92 GB peak |
| Growing 64/128/256/512/1024 cache, batch 8 | 12.224 s | Three runs; about 3.22 GB peak |
| Growing cache with reused output buffers | 12.232 s | Two exploratory runs; about 3.10 GB peak |
| **Final portable bundle, cache growth and output reuse** | **12.186 s** | **3.70× faster than C++; 3.14 GB peak** |
| Fully fused 48-layer encoder | 12.321 s | No convincing improvement; four stages retained |

Timings include feature extraction, encoding, host transfers, cached decoding
and tokenization. They exclude model preparation, the warmup pass, file
decoding and chunk planning. Memory is the maximum *simultaneous* sum of task
physical footprint and ANE `neural_nofootprint_total`, sampled every 20 ms;
do not sum separately sampled peaks. Values are decimal GB. C++ reports its
client physical footprint (about 2.71 GB). These measurements are not iPhone results.

The independent full FP32 reference and Core AI both score **42/2,220 = 1.8919%**
with Whisper English normalization and **51/2,219 = 2.2983%** with the benchmark's
primary normalization. Their complete text differs only by one comma; 35/36
chunks have identical token sequences. Fixed/growing caches, output reuse and
batch 8/32 produce identical Core AI tokens. C++ scores 41 and 50 errors,
respectively: one fewer error than the FP32 reference on this recording.

The reference encoder is independently run in FP32 through native Transformers
layers on MPS, with one stage resident at a time to stay within memory. The
decoder is the native Transformers implementation on CPU. Staging changes
weight lifetimes, not attention context. The 20-second MPS encoder matches the
all-CPU FP32 oracle to 9.59e-7 relative RMS and produces identical tokens. This
is a correctness oracle, not an optimized reference throughput claim.

## Changes that mattered

- The encoder uses the complete finite Fourier relative-position formulation
  learned from Parakeet/TurboCTC, specialized to Cohere's 160-dimensional heads.
  Every learned relative offset and every attention position is retained.
- The fused decoder executes all eight layers in one graph call per token,
  sharing dense weights across independent chunks. Every lane has separate
  cross-attention, self-attention history and stopping state.
- **Cache layout dominated the first decoder experiment.** Putting batch size
  one on the innermost axis caused severe ANE padding waste: the 20-second clip
  took 11.143 s and used about 10.74 GB. Time-contiguous caches and host embedding-only loading reduced the FP16
  decoder version to 0.619 s and about 2.59 GB. The matched C++ clip was 0.764 s.
  This is why placement flags alone cannot establish efficiency.
- Cache growth avoids copying and attending to 256 positions from the first
  token. Existing states are copied exactly, and 1,024 positions remain
  available. Exceeding the checkpoint's positional limit is an error, never
  silent transcript truncation.
- Output buffers alternate between two allocations; no input/output aliasing
  is assumed. This reduced memory without changing token results.
- Partitioned vocabulary argmax returns eight local IDs and scores, preserving
  first-index ties while keeping every local index exactly representable in FP16.
- The host needs only about 71 MB of embeddings, not the entire 675 MB FP32 CPU
  decoder sidecar. `Models/Cohere/package.py` omits reference/CPU-only files.

The FP16 GPU decoder experiment took 0.944 s for the 20-second clip, slower
than ANE. Batch 32 saved less than a second on the full recording while adding
about 2 GB to the fixed-cache memory peak; batch 8 remains the default.

## Reproduction

See [authoring and library usage](../../Models/Cohere/README.md). Export the
chunk plan with `--chunks PLAN.txt` in `cohere-coreai-bench`, then give that
exact file to `transcribecpp.cpp`'s benchmark. Use `--profile` for host stage
timing; concurrent encoder scope sums are **not** encoder wall time.

The complete published, debug-stripped bundle was remeasured after deleting
all seven assets' entries through public `AIModelCache.deleteEntries` in the
benchmark executable. Preparation took **180.475 s (3 min 0.5 s)**, including
the subsampler, four encoders, both decoder assets and all static entry points.
A separate cached process took **0.1096 s**. These timings exclude the cache
invalidation call, warmup and transcription. Underlying ANE cache state remains
unobservable; this is an observed public-cache-reset measurement rather than
a guarantee about every cache layer. The short-clip tokens exactly match prior
qualification. Raw reports are in `published-preparation-2026-09-26.json`.

`Benchmarks/Granite/record_placement.py` records public Instruments Core AI,
Neural Engine, Metal and application signposts. The cache audit script inspects
compiler metadata for diagnosis only; shipping code does not depend on those
internal file formats. Actual ANE intervals are needed to verify execution,
and they still do not directly measure ALU occupancy.

The final portable bundle is 2,249,946,145 bytes (about 2.25 GB; see its manifest
for exact file sizes). Final 20-second clip times were 0.448, 0.518 and 0.529 s,
median **0.518 s**, with the same transcript as the native FP32 reference.

The full-recording trace contains **756 ANE predictions and zero GPU intervals**.
All 180 encoder/subsampling scopes and all five decoder batch scopes contain
ANE predictions. The union of ANE prediction intervals is 11.232 s in a
12.583-second traced run. This roughly 89% interval coverage is **not** an ALU
utilization estimate. Concurrent encoder scopes overlap, so per-stage hardware
counts must not be added. See `placement-2026-09-26.json` and the raw evidence archive.

After the fused experiment, two older encoder specializations failed to load.
The final runtime recovered them once using public `AIModelCache.deleteEntry`,
then reproduced the same tokens and speed. That recovery took 54.663 s in total
preparation; it is excluded from inference. The underlying cache-loss cause was
not proven. The runtime reports a retry through its preparation callback and
propagates a second failure rather than silently changing placement.

[Machine-readable results](results-2026-09-26.json) record individual runs.
The initial quality corpus is English JFK. Multilingual quality, word timing,
iPhone performance and Lexeme UI integration are separate from this runtime
benchmark. The source assets are
[published on Hugging Face](https://huggingface.co/coder543/cohere-transcribe-coreai).

## Complete CLI file pass

The regular `sttcoreai` CLI was tested using the portable bundle alone, with
no CPU decoder weights or authoring files available in that bundle. Its first
20-second transcription took 192.27 s including first-use compilation in the
CLI's separate process cache. The output exactly matched the FP32 reference.

Three subsequent **new CLI processes** transcribed the full recording in
12.195, 12.245, 12.174 s
(median **12.195 s**). These times include process startup, cached model
preparation, file reading, chunk planning and JSON output. Each run emitted
36 ordered segments covering all 17,525,122 samples, and every token matched
the benchmark runtime. This establishes that the measured speed is available
through the normal library/CLI path.


Published-source repeat: **0.411 s** for the 20-second excerpt and **11.949 s**
for the full speech (three warm runs each). Every full-recording token matches
the prior final bundle, with normal thermal state. These values are the current
public-card timings; the earlier development measurements above remain evidence.
