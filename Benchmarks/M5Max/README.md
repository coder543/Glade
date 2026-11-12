# M5 Max speech-model qualification — November 9, 2026

All catalog model families were exercised on a MacBook Pro with M5 Max:
18 CPU cores, 40 GPU cores, 16 Neural Engine cores, 64 GB unified memory,
614 GB/s nominal memory bandwidth; macOS 27.2.1 (26B8132), Xcode 27.2 (27B52).
Release Glade runtime revision `0b55cd6817371c0609530c208b436c97822b48f4`;
MLX Swift 0.32.3 where applicable. This is a performance survey, not a new
multilingual accuracy study.

The individual warm passes, original reports, model-file inventories, runtime
configuration, input identities and harness provenance are recorded in AITracker:
**210 results**, including power, batching, delivery and native-timing controls.
Supporting tasks use typed `audioTask` values `align`, `diarize` and `vad` and
separate shared inputs from transcription. `results.json` contains the public
summary and selected per-pass measurements; report SHA-256 values identify
original artifacts in AITracker.

## Method

Each case has a complete warmup, then three measured passes. Tables report
medians, except the long Paradee comparison pools two consecutive three-pass
sets per version. Preparation and output-file writing are excluded. ASR CLI
timers include audio reading, planning, frontend, model execution and cleanup.
TTS session timers include text processing, generation, codec and output delivery;
text-file reading and model unloading happen outside the clock. Native ASR
controls start from preloaded PCM and exclude file reading and planning. Keep
these scopes separate when comparing historical M3 results.

Runs were sequential. AC power was used; the power setting is recorded with
each result. Bark Pro, Ultra, Cohere, Qwen and the long Kokoro run used Automatic;
remaining primary runs used High Power. A repeated Paradee v1.0 long-text control
measured 170.5× in Automatic versus 171.0× in High Power, less than 1% apart.
That bounds this control's power-mode effect, not every model's.

ASR uses the complete 1,095.320125-second JFK Rice speech, mono 16 kHz PCM,
SHA-256 `4c75c2e9e8beaf7140f5d6dc496f36def3d1084a10f7b363482d0bcbc675ce2b`.
Every sample is retained. TTS short controls share this 15-word source:

> Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.

RTFx is generated/input audio seconds divided by processing seconds. TTS WPM
is source words × 60 / processing seconds. Different voices, samplers, sample
rates, output durations and request structures remain explicit; equal text does
not make their acoustic workloads identical. Streaming consumes PCM without
real-time playback waits. Reference encoding is excluded; encoded voices are
prepared before the clock.

## ASR

| Model/profile | Processing | RTFx | Power |
| --- | ---: | ---: | --- |
| Bark Pro (published) | 3.334 s | 328.6× | Automatic |
| Bark Plus | 3.121 s | 350.9× | High Power |
| Parakeet Ultra | 2.313 s | 473.6× | Automatic |
| Cohere Transcribe | 8.874 s | 123.4× | Automatic |
| Qwen3-ASR 1.7B | 24.697 s | 44.3× | Automatic |
| Parakeet V2 Fast | 1.720 s | 636.9× | High Power |
| Parakeet V2 Quality | 4.621 s | 237.0× | High Power |
| Parakeet V3 Fast | 1.847 s | 593.1× | High Power |
| Parakeet V3 Quality | 6.145 s | 178.3× | High Power |
| Granite 5 TurboCTC | 2.350 s | 466.1× | High Power |
| Granite 4.1 NAR | 12.825 s | 85.4× | High Power |
| Parakeet 110M Fast TDT | 0.607 s | 1,805.9× | High Power |
| Parakeet 110M Quality TDT | 2.108 s | 519.7× | High Power |
| Parakeet 110M Core ML TDT | 0.585 s | 1,871.1× | High Power |
| Phonon-2 LUT4 | 4.061 s | 269.7× | High Power |
| Phonon-2 LUT6 | 1.897 s | 577.4× | High Power |
| Phonon-2 size-focused | 3.368 s | 325.3× | High Power |
| Nemotron English 1.12 s | 9.334 s | 117.4× | High Power |
| Nemotron multilingual 1.12 s | 10.621 s | 103.1× | High Power |
| Parakeet 110M Fast CTC | 0.544 s | 2,014.1× | High Power |
| Parakeet 110M Quality CTC | 0.988 s | 1,109.1× | High Power |
| Parakeet 110M Core ML CTC | 0.541 s | 2,026.0× | High Power |

The 110M Core ML bundle uses `fastPrediction`, CPU+ANE and four concurrent
requests. Other ASR cases use Core AI. The Nemotron measurements are unpaced
catch-up with the 1.12-second quality profile and no low-latency preview pass.
The Bark Pro row uses the exact published bundle, separately from a repackaged
candidate retained in AITracker.

## TTS: common short input, one lane

All rows use the Sunlight passage and complete resident delivery unless marked
phased. Each model keeps its published sampler defaults, with the declared seed.
Kokoro and Paradee include their complete Misaki text frontend.

| Model | Voice / seed / compute request | Audio | Generation | RTFx | WPM |
| --- | --- | ---: | ---: | ---: | ---: |
| Kokoro | Heart / 42 / automatic | 6.12 s | 0.094 s | 65.27× | 9,591 |
| Paradee v1.0 | Heart / 42 / automatic | 6.90 s | 0.093 s | 74.07× | 9,662 |
| Paradee v1.1 | Heart / 42 / automatic | 6.90 s | 0.073 s | 94.30× | 12,300 |
| Pocket original | Alba / 42 / automatic | 5.12 s | 0.177 s | 28.91× | 5,083 |
| Pocket 18.2M | Alba / 42 / ANE-preferred | 5.36 s | 0.183 s | 29.24× | 4,910 |
| Pocket 18.2M REFL | Alba / 42 / ANE-preferred | 5.36 s | 0.184 s | 29.16× | 4,897 |
| Pocket 6.9M | Alba / 42 / ANE-preferred | 5.44 s | 0.110 s | 49.62× | 8,209 |
| Pocket 6.9M REFL | Alba / 42 / ANE-preferred | 5.52 s | 0.112 s | 49.11× | 8,007 |
| Pocket 1.9M | Alba / 42 / ANE-preferred | 5.12 s | 0.074 s | 68.84× | 12,102 |
| Pocket 1.9M REFL | Alba / 42 / ANE-preferred | 5.12 s | 0.073 s | 70.46× | 12,385 |
| Ming 0.5B | Unconditioned / 1895 / automatic | 6.10 s | 2.586 s | 2.36× | 348 |
| Ming Tiny | US_James / 1234 / GPU+ANE, phased | 6.56 s | 6.746 s | 0.97× | 133 |
| MOSS Nano | Kokoro Adam / 42 / ANE-preferred | 5.76 s | 1.963 s | 2.93× | 459 |
| MOSS Local 4B | Kokoro Adam / 42 / MLX GPU + ANE-preferred codec | 5.68 s | 1.634 s | 3.48× | 551 |
| MOSS v1.5 8B | Kokoro Adam / 42 / MLX GPU + ANE-preferred codec | 6.40 s | 1.448 s | 4.42× | 621 |

Ming emits 44.1 kHz mono. MOSS Local/Nano emit 48 kHz stereo; MOSS 8B,
Kokoro, Paradee and Pocket emit 24 kHz mono. CPU is also involved in host work.
Compute requests are not a claim of exclusive accelerator execution.

### Small Pocket: CPU control

Same source, Alba, seed 42 and temperature 0.3. These models have sufficiently
small decode work that accelerator overhead can dominate.

| Variant | ANE-preferred RTFx | CPU RTFx | CPU WPM |
| --- | ---: | ---: | ---: |
| 18.2M | 29.24× | 70.29× | 11,803 |
| 18.2M REFL | 29.16× | 69.72× | 11,707 |
| 6.9M | 49.62× | 48.26× | 7,985 |
| 6.9M REFL | 49.11× | 48.52× | 7,688 |
| 1.9M | 68.84× | 99.17× | 17,432 |
| 1.9M REFL | 70.46× | 99.48× | 17,487 |

### Long Kokoro/Paradee

Complete reference transcript of the JFK speech, 2,201 source words,
SHA-256 `e7d657e9ae6e02f19ac22b077ec3af205139aa4f81ae44afec173bf21ee4062b`;
Heart, native speed 1.0, complete text-to-audio including Misaki. Default full
phoneme context is retained, without short-context truncation.

| Model | Audio | Generation | RTFx | WPM |
| --- | ---: | ---: | ---: | ---: |
| Kokoro | 732.62 s | 5.756 s | 127.3× | 22,945 |
| Paradee v1.0 | 748.68 s | 4.377 s | 171.0× | 30,171 |
| Paradee v1.1 | 748.68 s | 5.303 s | 141.2× | 24,901 |

V1.1 is faster on the short shared passage, slower on this long workload.
Separate phoneme-input traces show both versions' text stages on GPU, v1.1's
head on ANE, and prosody/acoustic stages on GPU. V1.0 uses a GPU vocoder;
v1.1's CPU source-filter work is a plausible contributor to its long-input
ranking. It is not proven to be the only cause. Invalidating the public v1.1
cache did not change text-stage placement; that does not guarantee a fresh
underlying compiler cache. These diagnostic timings exclude Misaki and are
not substituted for the full text-to-audio numbers above.

### Independent-request batching

Ming uses four independent Sunlight requests (60 source words); MOSS uses the
first eight entries of `Benchmarks/MOSS/short-texts.json` (201 source words).
Kokoro Adam conditions MOSS, seed 42; Ming is unconditioned, seed 1895.
Each MOSS sweep has a 1 GiB KV allowance. These are aggregate throughput tests.

| Model | Lane cap | Actual peak | Audio | Generation | Aggregate RTFx | WPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ming 0.5B | 1 | 1 | 24.40 s | 10.589 s | 2.30× | 340 |
| Ming 0.5B | 4 | 4 | 24.40 s | 3.715 s | 6.57× | 969 |
| MOSS Local 4B | 1 | 1 | 65.28 s | 18.336 s | 3.56× | 658 |
| MOSS Local 4B | 2 | 2 | 65.36 s | 14.798 s | 4.42× | 815 |
| MOSS Local 4B | 4 | 4 | 65.28 s | 12.346 s | 5.29× | 977 |
| MOSS Local 4B | 8 | 7 | 67.92 s | 12.844 s | 5.29× | 939 |
| MOSS v1.5 8B | 1 | 1 | 66.16 s | 12.474 s | 5.30× | 967 |
| MOSS v1.5 8B | 2 | 2 | 67.20 s | 8.251 s | 8.14× | 1,462 |
| MOSS v1.5 8B | 4 | 4 | 65.04 s | 5.950 s | 10.93× | 2,027 |
| MOSS v1.5 8B | 8 | 7 | 62.96 s | 6.151 s | 10.24× | 1,961 |

Four lanes are the practical sweet spot for MOSS here: the eight-lane cap
admits seven lanes and does not improve WPM. Output duration changes across
batch shapes because sampling is affected by numerical rounding. Higher
aggregate RTFx does not mean every lane streams at that rate. Ordinary Ming
voice-cloning fragments reuse fixed reference conditioning; sequential fragments
of one job retain native RNG progression and are not treated as independent jobs.

## Supporting models

Native harnesses, preloaded PCM, one warmup then three measured passes.
Alignment uses the supplied 25-word reference for the first 20 seconds of JFK;
diarization and VAD use the full 1,095.3 seconds. No ASR time is included.

| Task/model | Input duration | Processing | RTFx |
| --- | ---: | ---: | ---: |
| MFA English | 20.0 s | 0.0245 s | 817.8× |
| Qwen3 ForcedAligner | 20.0 s | 0.0855 s | 234.0× |
| Nemotron Diarization fast32 | 1,095.3 s | 4.4741 s | 244.8× |
| Nemotron Diarization fast128 | 1,095.3 s | 1.6390 s | 668.3× |
| Silero VAD, CPU | 1,095.3 s | 0.6177 s | 1,773.3× |

## Scaling, placement and preparation

Against the previously published M3 MacBook Air measurements, much ANE-heavy
ASR improves only about 1.05–1.3×; Qwen is about 1.7× and Nemotron English about
1.9×. Long Kokoro improves from 19.2× to 127.3×, about 6.6×. Historical host
versions and timer scopes differ, so these ratios identify investigation targets
rather than isolate hardware causality.

Preloaded native controls reach 648.9× for V2 Fast and 497.3× for Granite 5,
versus their CLI rates of 636.9× and 466.1×. The extra CLI work explains part,
not all, of the modest scaling. Separate single-encoder-request traces show:

| Control | Verified scopes | ANE predictions | Target-process GPU intervals |
| --- | --- | ---: | ---: |
| V2 Fast, full JFK | 74 subsampling + 74 encoder + one complete batched decoder | 240 | 0 |
| Granite 5, full JFK | 21 frontend + 21 encoder | 21 | 0 |
| MOSS Nano, Sunlight warmup + one measured pass | 8 prefill + 144 global decode + 2,450 local decode + 40 codec | 2,642 | 0 |

These traces establish execution for their controls, not arithmetic utilization,
energy use or the placement of a differently concurrent run. They do not show
an isolated GPU fallback explaining the weaker ASR gains. Nano scope counts were
checked against the 215-row prompt, 64-position prefill capacity, 72 generated
audio frames per pass and four codec groups. Traced times are diagnostic only.

The V2 control permits the benchmark harness's explicit decoder-rounding option:
three batched runs produced identical token arrays. Against the single-item
control, simple lowercase/punctuation-stripped word edit distance is 94 versus
92 errors out of 2,219 reference words. This is a small stable FP16 batch-rounding
difference, not a new Whisper-normalized WER score. Keep it separate from the
older model cards' accuracy measurements.

**Granite 4.1 needs graph-preparation rework:** first observed preparation was
19 min 14 s across 59 assets. This is recorded in `TODO.md`. Qwen ForcedAligner's
first observed preparation was 6 min 52 s, including seven expensive text-stage
assets. These are observed cache histories, not controlled pristine-cache
compilation tests. Cached loads and preparation are excluded from warm RTFx;
durable specialization logs and original native reports preserve the costs.

No new broad multilingual, human word-boundary, diarization or perceptual TTS
accuracy claim follows from this throughput survey. Process-footprint fields in
AITracker exclude unattributed driver/system allocations; they are not total
accelerator-residency measurements. The MOSS batching runs did not induce swap
in the observed system counters.
