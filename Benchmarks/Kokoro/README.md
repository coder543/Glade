# Kokoro-82M on M3

October 8, 2026. M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), Xcode 27,
Swift 6.4. Original checkpoint `hexgrad/Kokoro-82M` at
`f3ff3571791e39611d31c381e3a41a3af07b4987`; Kokoro Python 0.9.4,
PyTorch 2.9.0, transformers 5.12.1, coreai-torch 0.4.2.

These are unpublished experimental bundles, not a release or iPhone qualification.
The [full-transcript experiment](LongForm.md) measures complete JFK generation,
four-chunk generator batching, memory and Cohere round-trip word errors.
The [export/runtime design](../../Models/Kokoro/README.md) uses ANE-preferred text,
prosody and acoustic graphs, FP32 CPU bidirectional recurrence, and an explicitly
GPU waveform generator. All Apple runtime/cache APIs are public.

## Warm phonemes-to-PCM performance

Input: “Hello, this is a test of speech synthesis on the Apple Neural Engine.”
Original Misaki phonemes, `af_heart`, speed 1, 70 tokens including boundaries,
183 acoustic frames, **4.575 seconds of generated audio**. Five measured runs
after preparation and one warmup; medians. Packing, duration prediction, neural
inference, harmonic synthesis and inverse STFT are included. G2P, preparation and
WAV writing are excluded. No teacher-duration override in these rows.

| Runtime/profile | Median | RTFx |
| --- | ---: | ---: |
| Core AI, 96 token / 192 frame capacity, final verification | **142 ms** | **32.3×** |
| Core AI, 128 token / 256 frame capacity | 169 ms | 27.0× |
| FluidAudio Kokoro v3, default hybrid policy | 230 ms | 20.0× |
| MLX-Audio 0.5.8 / MLX 0.32.3, FP16 | 323 ms | 14.1× |
| Original PyTorch, MPS, FP32 | 360 ms | 12.7× |
| Original PyTorch, CPU, FP32, 4 threads | 567 ms | 8.1× |
| FluidAudio Kokoro legacy, OS 27 default policy | 3,641 ms | 1.3× |

The initial compact five-run median was 133 ms (34.3×); a separate final-build
verification was 142 ms (32.3×), about 6% variation. The final result is 2.3×
faster than this MLX control on this sentence.
It has less padding and a smaller maximum utterance (4.8 seconds versus 6.4).
This is one sentence on one Mac, not a general performance or voice-quality
ranking. Both profiles preserve the entire utterance and use the same weights.
A 2-thread PyTorch CPU control took 674 ms (6.8×); the table uses the faster
4-thread result. An attempted FP16 PyTorch MPS control aborted inside
`MPSNDArrayMatrixMultiplication` with mismatched destination/accumulator types;
it yielded no valid timing.

MLX uses its public `Model` implementation in evaluation mode. The same original
checkpoint is sanitized once through that implementation and stored as FP16;
no unrelated community checkpoint is substituted. MLX's weight-normalization
representation and FP16 recurrent math differ from the Swift CPU FP32 path.
FluidAudio produced 4.600 seconds (184 frames), versus 4.575 seconds (183 frames)
for the other rows. Each RTFx uses that runtime's generated duration. Both FluidAudio
routes received the same 70 input tokens; the 25 ms difference is one predicted
acoustic frame, not omitted input.

### FluidAudio comparison

The compact Core AI profile is about **1.6× faster than FluidAudio v3** on this
sentence. The unchanged SDK is pinned to
`0c0f113e8db4b862b19a99ce9fd7c9da73324f5f` for measurement provenance. The
[public-API harness](FluidAudioReference/README.md) uses the same original IPA,
voice and speed, with preparation and G2P outside timing. Raw reports, including
all five run times, are in [fluid-comparison-2026-10-08.json](fluid-comparison-2026-10-08.json).

According to [FluidAudio's documentation](https://github.com/FluidInference/FluidAudio/blob/0c0f113e8db4b862b19a99ce9fd7c9da73324f5f/Documentation/TTS/KokoroAne.md),
v3 is an opt-in CPU/ANE/GPU hybrid, while existing callers default to legacy.
On OS 27 the legacy policy requests CPU-only noise/tail stages. The new v3 route
is the primary speed comparison here; the slower legacy result is specific to
its OS-dependent default policy, not a general limit on FluidAudio.

V3 exposes 32/64-token ALBERT buckets before a dynamic fallback; this 70-token
input exceeds those static buckets. Its decoder uses a 200-frame bucket for this
input, versus our 192-frame capacity. Those differences may contribute to the
gap, but they have not been isolated experimentally. Public v3 stage medians are
36.8 ms ALBERT, 15.0 ms post-ALBERT, 1.0 ms alignment, 12.8 ms prosody,
4.3 ms native source, 3.5 ms decoder and 121.1 ms generator. Their sum does not
include every wrapper/transfer cost in the timed call. Neither these timings nor
the duration agreement establish perceptual equivalence; no voice-quality
ranking is claimed.

### Padding control

“Hello.” produces 1.350 seconds, 8 tokens, 54 acoustic frames.

| Runtime/profile | Median | RTFx |
| --- | ---: | ---: |
| Core AI, 32 tokens / 64 frames | **47.6 ms** | **28.4×** |
| Core AI, 128 tokens / 256 frames | 152.4 ms | 8.9× |
| FluidAudio Kokoro v3 | 57.2 ms | 23.6× |

The small shape is 3.2× faster for identical phonemes/durations. Instance
normalization masks preserve full-utterance statistics; this is a padding
experiment, not independent waveform chunking. Separate research bundles retain
identical learned weights; a production multi-profile packaging policy is not
implemented here. `am_adam` at speed 1.2 was also exercised: 4.05 seconds of audio
in 174 ms (23.2×) using the general profile.
For “Hello.”, our smaller profile is about **1.2× faster than FluidAudio v3**.
The advantage depends on input length and profile, rather than being a constant
runtime multiplier.

## Memory and preparation

Core AI samples public Mach task accounting every 20 ms, including preparation
and warmup. The following sum is the client physical footprint plus its neural
no-footprint ledger, captured together in each sample. It is a sampled peak,
not a guarantee that every brief peak or external compiler/driver allocation is
captured.

Using the same sampling interval and accounting sum, FluidAudio v3 peaked at
**1.71 GiB**, versus **467 MiB** for our compact profile. These include preparation
and warmup allocations, exclude G2P in both harnesses, and are client-process
measurements rather than theoretical weight sizes or system-wide peaks.

| Core AI profile | Sampled peak | Observed preparation |
| --- | ---: | ---: |
| 32 / 64 | 358 MiB | 5.78 s |
| 96 / 192 | 467 MiB | 7.02 s |
| 128 / 256 | 523 MiB | 8.40 s |

The general preparation measurement follows model-specific invalidation through
`STTModelCache.deleteEntries`, using Core AI's public cache API. Underlying driver
caches are not fully observable. Subsequent general process loads measured about
0.13–0.30 seconds. The smaller-profile preparation measurements are first observed
loads, not independently purged driver caches.

The general distribution files occupy about **181 MiB**: four `.aimodel` assets,
FP32 CPU weights, two voice tables and metadata/notices. Fixtures and generated
audio are excluded. CPU recurrence is deliberately FP32, contributing about
43 MiB. A two-profile download strategy has not been measured.

MLX's final run reported 259 MiB peak RSS, **1.06 GiB peak active Metal memory**,
and 2.12 GiB Metal cache at the end. These counters have different scopes and must
not be summed as independent peaks. PyTorch MPS reported 1.30 GiB peak RSS and
1.24 GiB driver-allocated memory at the end (also overlapping scopes). Python
processes include their frameworks; these are not theoretical weight sizes.

## Numerical qualification and execution placement

FP32 rewritten/padded graphs match the original implementation below `4e-6`
relative RMS. Neural stages are then checked against original FP32 stage inputs:
text output approximately 0.97%, F0 0.19%, noise 0.32%, acoustic output 0.27%,
and GPU spectral output **0.028%** relative RMS in the general profile.
These are component comparisons, not a perceptual quality metric.

The native CPU signal path, driven by original F0 and matched Gaussian samples,
measures 0.34% relative magnitude error and 0.0046 radian magnitude-weighted
wrapped phase error. Inverse STFT agrees with the original waveform at `6.9e-7`
relative RMS. Whole-waveform/sample and raw wrapped-phase RMS can be misleading
when FP16 F0 slightly changes accumulated phase or RNG streams differ. The
benchmark's `--fixture` supplies the original Gaussian samples and durations for
controlled diagnostic comparisons; normal performance runs do not.

The final bounded Instruments capture of the compact profile includes twenty
utterances. Text, prosody and acoustic each have **20 ANE predictions and zero GPU
intervals**, one ANE prediction per stage call. The explicitly GPU generator has
zero ANE predictions and 242 target-process GPU intervals. The public recording-
start notification is confirmed before timed synthesis begins. Details are in
`results.json`.

The direct-mask text rewrite removed position/type integer gathers and boolean
mask construction. Before that rewrite, the general text stage had two ANE
predictions and two small GPU intervals per call.

Hardware intervals establish execution, not ALU occupancy. Dominant **useful,
unpadded** arithmetic from hooks on the original forward is:

| Stage | Useful GFLOPs |
| --- | ---: |
| Text, including attention products | 10.05 |
| CPU recurrence | 1.92 |
| Prosody | 2.79 |
| Acoustic decoder | 12.51 |
| Waveform generator | **225.05** |

A MAC counts as two operations. Normalization, activation, gather and FFT work
are excluded. The generator is about 89% of this arithmetic and remains the main
optimization opportunity. Its GPU placement means front-stage ANE execution
alone does not realize the architecture's full ANE potential.

## Rejected or unresolved experiments

- **Linear/chunk/unsqueeze conditioning:** Core AI applied beta along time when
  both dimensions were 512. Statistics/gamma/beta were individually correct;
  the combined acoustic output had about 14% error. Four-dimensional conditioning
  convolution reduced it to the expected FP16 error range.
- **FP16 vocoder on ANE:** successful preparation followed by an inference
  assertion (`MPSGraph`, code -19) at both 64- and 256-frame capacities.
- **Split generator:** first-resolution graphs could execute, but some ANE-preferred
  variants differed by about 60% RMS. GPU controls for the same graph agreed
  closely. Exposing intermediate outputs changed the selected plan and results;
  that does not isolate a single bad operator.
- **Cosine identity, depthwise alpha projections, polynomial sine and skipping
  authoring optimization:** no qualified faster ANE generator. The polynomial
  candidate produced particularly large errors and was rejected.
- **FP32 generator statistics:** correct GPU output; an ANE-preferred whole graph
  also returned correct output at approximately the same latency. It is not
  evidence of efficient ANE generation.

No approximate activation, waveform chunking, or incorrect generator variant is
used by the qualified runtime. Diagnostic scripts/assets remain outside Git on
private scratch storage storage.

## Reproduce

```sh
python Benchmarks/Kokoro/reference_bench.py --checkpoint /path/to/upstream \
  --reference /path/to/bundle/reference.json --device mps --output /path/to/reference.json
python Benchmarks/Kokoro/graph_probe.py --model /path/to/bundle \
  --output /path/to/stages.json
.build/release/kokoro-coreai-bench --model /path/to/bundle \
  --output /path/to/result.json --runs 5
python Benchmarks/Kokoro/trace.py --binary .build/release/kokoro-coreai-bench \
  --model /path/to/bundle --output /path/to/new-trace-directory
```

The trace driver warms first, waits for the public Instruments recording-start
notification, then releases timed synthesis. It passes a minimal environment so
shell credentials are not recorded. Export the `os-signpost`, `ane-hw-intervals`
and `metal-gpu-intervals` tables as `signposts.xml`, `ane.xml`, `gpu.xml`, then run
`analyze_placement.py`. Ordinary tests are model-free. An explicit Mac-only signal
fixture check requires both `KOKORO_REFERENCE_QUALIFICATION=1` and
`KOKORO_REFERENCE_FIXTURE=/path/to/bundle`; a path alone cannot enable it.
