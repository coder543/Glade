# Kokoro with upstream long-input context

October 8, 2026; M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), Swift 6.4
Release. Unpublished Mac qualification. The input is the complete 2,201-word
“We choose to go to the Moon” reference. The original Kokoro/Misaki plan supplies
**41 chunks**, up to **509 phoneme symbols**. The Core AI profile has 512 text
positions including boundaries and 1,280 acoustic frames (32 seconds).

## Complete native-plan comparison

All rows use the same original cleaned IPA, `af_heart`, speed 1 and the exact
41-chunk plan. No chunks are shortened, independently windowed or omitted.
Full-utterance normalization excludes padding. G2P, model preparation and WAV
writing are separate; recurrent prediction, signal processing, cache cleanup
and all neural predictions are included in synthesis time. RTFx uses generated
duration, not the original recording's duration.

| Runtime | Generated audio | Synthesis | RTFx | Accounted peak memory |
| --- | ---: | ---: | ---: | ---: |
| **Core AI, native-context profile** | **12 min 13 s** | **34.44 s** | **21.3×** | **1.31 GiB** |
| MLX-Audio FP16, original model | 12 min 13 s | 53.37 s | 13.7× | 3.48 GiB |
| FluidAudio v3, original public API | 12 min 13 s | 467.89 s | 1.6× | 7.97 GiB |

Core AI takes approximately **1.55× less time than MLX** and **13.6× less than
this FluidAudio control**. These are complete warm passes, not short-clip
extrapolations. The unchanged FluidAudio native-plan control was measured earlier
on the same hardware; it is not a new rerun. Its fast vocoder handles at most
200 acoustic frames, so 40 of the 41 original-sized chunks used its tail path.
This compares supported execution paths, rather than claiming identical
placement or precision across runtimes.

MLX-Audio is 0.5.8, MLX 0.32.3. Per-chunk transient cache clearing matches its
generation cleanup and is included in timing. The control limits reusable cache
to 1 GiB and Metal allocation to 4 GiB, keeping the full pass bounded. Its peak
client physical footprint is 3.74 GB, despite a peak RSS of only 335 MB; GPU
allocations make RSS an unsuitable comparison here. All memory columns use
simultaneous client physical footprint plus neural no-footprint accounting,
sampled every 20 ms, including preparation/warmup and excluding external compiler
processes. Source packages and exact benchmark revisions are recorded in
[results](native-context-results-2026-10-08.json).

The first ANE-preferred large frontend pass measured **34.54 s (21.2×)**. The
selected explicit GPU frontend pass measured **34.44 s (21.3×)** and produced a
**byte-identical WAV**, with identical predicted durations and sample counts.
Both render exactly 41 chunks. Changing the placement preference avoids repeated
attempts to compile a rejected ANE plan; it is not a demonstrated runtime gain.

The selected bundle is **189.7 MB**, only **106 KB larger** than the compact
96-position/192-frame control. Learned weights are unchanged. Preparation after
public model-specific cache deletion measured **7.04 seconds**; an uncleared load
measured 2.50 seconds including CPU resources. The first large frontend ANE-preferred
preparation measured 12.40 seconds and included failed ANE compilation attempts.
Public cache deletion does not prove pristine underlying driver/compiler caches.

## Context and coherence

The prior compact benchmark split the same complete IPA into 240 pieces of at
most 64 symbols. It generated **13 min 39 s** in **33.34 seconds (24.6×)** and
accounted for 458 MiB. The native-context run takes only about 3.3% more wall
time, but produces shorter speech, so its RTFx is lower. Longer chunks change
boundary-token durations, length-dependent voice selection and prosodic context.
Equal phoneme coverage alone does not make the compact plan prosodically
equivalent to upstream.

Cohere's complete-output check gives:

| Generated output | Normalized word errors | Round-trip WER |
| --- | ---: | ---: |
| Core AI native context | 9 / 2,220 | **0.41%** |
| MLX native context | 9 / 2,220 | **0.41%** |
| FluidAudio native context | 10 / 2,220 | **0.45%** |
| Earlier Core AI compact plan | 17 / 2,220 | **0.77%** |

All outputs are coherent approximations of the complete input, without large
missing or repeated passages. This includes ASR errors and is not MOS or a
precise ranking of perceptual prosody. Context restoration follows the model's
source plan; listening/MOS comparison was not performed. Cohere revision is
`fe70d0d31095b1c02bd6c41a151be854948caa8d`.

## Numerical and hardware qualification

The longest native control chunk generates 28.3 seconds. Its source FP32 fixture
has 476 phonemes, 478 token positions and 1,134 acoustic frames. It qualifies the
large profile close to capacity rather than using only a short padded fixture.

- FP32 graph rewrites match original text/prosody/acoustic/spectrum outputs at
  relative RMS below **4.4e-6**.
- With original stage inputs, large-profile Core AI errors are approximately
  **1.01%** for ALBERT output, **0.03–0.04%** for prosody,
  **0.09%** for acoustic latents and **0.03%** for generator spectrum.
- End-to-end teacher-duration/source-Gaussian qualification reports **0.23% F0**,
  **0.11% noise**, **0.15% latent** and **5.37% spectrum** differences. Small pitch
  errors accumulate phase over the 28-second utterance: the 86% harmonic-source
  RMS difference is not evidence of lost text or incorrect standalone generator
  math. Full-output coherence is checked independently above.
- The selected hardware trace covers three complete long-utterance predictions:
  one ANE prediction and zero GPU intervals for every text graph, and GPU activity
  for every prosody/acoustic/vocoder graph. CPU handles recurrence and signal
  processing. The larger profile is **not an all-ANE pipeline**.

For the larger frontend, Apple's ANE compiler reports
`Codegen Error: Failed to HandleANELayer`, then Core AI returns a successfully
loaded fallback. Both prosody and acoustic scopes are GPU in the traced control.
Attempts at hierarchical sum/max reductions, exact convolution-based averaging
and a 1,536-frame profile did not fix the ANE failure. A flat reduction compiled
but produced roughly 37% F0 and 57% noise error and was rejected. These attempts
do not isolate the compiler's internal failing operation. The selected graphs
retain the original qualified reduction math and explicitly request GPU for
these larger stages. Failed authoring alternatives are archived outside Git.

### Exact frontend tiling experiment

Temporal convolution tiles retain the complete kernel overlap, and their
outputs are reassembled before normalization. A second design also tiles
normalization across 64-channel groups; each group still sees every valid time
position. The final design uses 128-position convolution output tiles and also
tiles learned depthwise upsampling and the nearest-neighbor residual shortcut.
None of these changes divides an utterance into independently normalized parts.

All three designs preserve source FP32 math: relative RMS is below **6.8e-7**
for the long prosody/acoustic fixture. Nevertheless, **every attempted ANE
specialization reports the same `Failed to HandleANELayer` compiler error**.
Core AI returns executable fallbacks. Five-call warm stage controls give:

| Design | Prosody | Acoustic | ANE compilation |
| --- | ---: | ---: | --- |
| Selected untiled GPU control | **10.59 ms** | **48.15 ms** | GPU explicitly requested |
| 256-position convolution tiles | 16.38 ms | Not tested | Failed |
| 256-position convolution tiles + 64-channel normalization | 19.30 ms | 51.22 ms | Both failed |
| 128-position convolution/upsampling tiles + 64-channel normalization | 21.86 ms | 51.38 ms | Both failed |

These are medians from the public Core AI Python runtime with the same original
28.35-second stage inputs, excluding preparation and following one warmup.
The tiled runtime outputs remain within **0.04% prosody / 0.10% latent RMS**
of the original FP32 outputs. The new candidates were not hardware-traced;
their timings describe successful fallback execution, not ANE-only performance.

Tiling did not overcome this compiler failure and made fallback execution
slower. No candidate warrants replacing the qualified frontend or another
full-pass benchmark. The selected complete pass remains **34.44 seconds**.
This does not establish an SRAM capacity limit or identify the failing operator.
Experiment sources, graphs and logs are retained in private scratch storage; rejected
tiling code is excluded from the implementation. Raw measurements are in
[tiling results](tiling-results-2026-10-08.json).

The selected pass spends **26.44 seconds (77%) in the GPU vocoder**, with about
2.44 seconds in prosody/acoustic predictions and 2.16 seconds in CPU recurrence.
Further throughput work should focus on the waveform generator and its padding
while retaining the complete source chunks. It must not substitute independently
normalized waveform windows.

## Reproduce

```sh
python Models/Kokoro/export.py --checkpoint /path/to/upstream \
  --output /path/to/native-bundle --tokens 512 --frames 1280 \
  --frontend-device gpu --phonemes-file /path/to/long-fixture.ipa
swift build -c release --product kokoro-coreai-bench
.build/release/kokoro-coreai-bench --model /path/to/native-bundle \
  --chunks /path/to/original-plan.json --chunk-set native_chunks \
  --output /path/to/result.json
python Benchmarks/Kokoro/trace.py --binary .build/release/kokoro-coreai-bench \
  --model /path/to/native-bundle --runs 3 --seconds 10 \
  --output /path/to/new-trace-directory
python Benchmarks/Kokoro/analyze_placement.py --directory /path/to/trace-directory \
  --expected-calls 3 --output /path/to/placement.json
```

The benchmark now rejects insufficient acoustic capacity instead of silently
recutting a supplied chunk. Raw source, weights, generated audio, diagnostics
and traces are retained in private scratch storage. No bundles have been uploaded.
