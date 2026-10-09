# Shared TTS interface qualification

October 8, 2026; M3 MacBook Air, 16 GB, macOS 27.0.1, Swift 6.4 Release.
These are functional/numerical controls for the shared Swift interfaces, not
cross-model speed rankings. Weights and audio remain outside Git. The API is
documented in [Models/TTS.md](../../Models/TTS.md); machine-readable measurements
are in [shared-interface-results-2026-10-08.json](shared-interface-results-2026-10-08.json).

## All four backends

Three copies of the short sentence were rendered through offline/resident and
online/phased sessions for the smaller models. Each input retained its own seed.
Kokoro used its 96-token, four-lane vocoder bundle; Paradee used its mixed W8/FP16
bundle; Pocket used W8 language weights and its qualified FP16 codec. All PCM
comparisons use decoded Float samples, not WAV container bytes.

| Backend | Generated audio | Online callbacks | Offline vs online PCM |
| --- | ---: | ---: | --- |
| Kokoro | 13.725 s | 3 | Identical, 329,400 samples |
| Paradee | 13.575 s | 3 | Identical, 325,800 samples |
| Pocket | 11.520 s | 18 | Identical, 276,480 samples |
| MOSS, two complete 197-word units | 157.360 s | 18 phased / 114 resident | Identical, 3,776,640 samples |

The MOSS control preserved language tokens and PCM across releasing/remapping
transformer weights and retaining codec history. Incremental resident output was
also identical to whole-codec decoding of the captured tokens. Phased blocks
accumulated at least 128 frames (10.24 s of audio), except the final remainder.

The MOSS playback-demand control stopped admitting work after its 20-second high
watermark, completed the admitted unit, then waited with **78.48 seconds both
delivered and complete**. A simulated player advanced to the five-second low
watermark, and generation resumed. No real-time playback pauses or energy
measurements are claimed. The shared phased control includes loading and a
deliberate wait; its wall time is not directly compared with the earlier warm
resident inference timing.

## Recovery while streaming a continuous batch

The first of two admitted MOSS sequences was deliberately limited to 512 positions
without changing the planner's normal budget. It ran out after 38.40 seconds of
raw audio; **20.16 seconds had already been delivered**. MFA established a safe
sentence boundary at **25.63 seconds**. The runtime retained that prefix and
generated only the remaining 744 of 1,159 source characters.

The other admitted sequence continued and completed. The recovery child filled
the earlier gap before that later waveform was delivered. The final waveform is
exactly the preserved prefix of generation 0, all of generation 2 (the suffix),
then all of generation 1. No delivered audio was retracted or replayed. The complete
output is 140.27 seconds; synthesis plus the simulated consumer took 99.82 seconds
after 1.22 seconds of explicit preparation. First audio arrived in 17.43 seconds.
This diagnostic cap is not a production short-output mode.

Cohere Transcribe recovered **394/394 normalized words with zero word edits**
from both this output and the non-runout control. Normalization lowercases words
and numbers, retains internal apostrophes and normalizes curly apostrophes. This
checks source coverage/coherence for these samples, not general perceptual quality.

## Word timings

MFA consumes a bounded acoustic window and the known source text. Word updates
append stable boundaries and exact UTF-16 source ranges. No ASR pass is needed.

| Control | Audio | Aligned words | Time inside MFA calls, including load |
| --- | ---: | ---: | ---: |
| Replayed unmodified MOSS control, first local run | 157.36 s | 394, complete | 9.48 s |
| Replayed recovered control, subsequent run | 140.27 s | 394, complete | 1.20 s |
| Integrated MOSS generation and incremental alignment | 78.48 s | 197, complete | 8.84 s |

The bundle was read from network scratch storage. These totals include the first
model load for each process; they are not a controlled cold/warm storage study.
The replay controls feed the generated recording in 1.28-second blocks, while the
integrated run calls alignment during synthesis. Enabling alignment preserved
all 1,883,520 output samples exactly. Every source range was checked against the
original text, all times lay inside the audio, and boundaries were monotonic.
The integrated run took 77.80 seconds after 1.43 seconds of preparation and
delivered its first audio at 15.47 seconds. A larger/perceptual alignment study
has not been performed for this TTS feature.

## Original codec control

The 78.48-second token stream was also decoded by the original whole-sequence
FP32 PyTorch audio tokenizer on the larger reference host. It has the same
1,883,520-sample length. The public Core AI FP16 codec differs by **5.60% relative
waveform RMS**, compared with 3.14% on the earlier four-second original fixture.
The converted codec is therefore not numerically lossless relative to FP32.
Its streaming/phase policies are bit-identical to one another, which is a
separate claim from conversion precision or perceptual quality.

## Model-free coverage

The focused suite covers scheduling, ordering, partial batches, cancellation,
backpressure, malformed results, buffer seeks/hysteresis, source preservation,
delayed codebooks, recovery after partial delivery, and cache ownership. Word
timing tests additionally cover bounded windows, Unicode source offsets, request
transitions, absolute seek offsets, missing orthographic text, unsupported
languages, malformed alignment results, and consumer failure. Tests do not load
any speech-model weights. Real controls use the explicit `tts-session-bench` tool.
