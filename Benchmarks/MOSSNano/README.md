# MOSS-TTS Nano measurements

[The measurement data](mac-and-iphone-2026-10-12.json) records complete native Swift
text-to-audio synthesis using the recommended upstream sampling defaults and the
same short English input, seed and reference conditioning. Three measured warm
Release passes follow one warmup; preparation and WAV writing are excluded.

| Device | Delivery | Audio | Processing | RTFx |
| --- | --- | ---: | ---: | ---: |
| M3 MacBook Air, 16 GB | Offline | 5.76 s | 2.54 s | 2.27× |
| M3 MacBook Air, 16 GB | Streaming | 5.76 s | 2.46 s | 2.34× |
| iPhone 15 Pro Max | Offline, cached models | 5.76 s | 2.77 s | 2.08× |

Mac streaming's first 1.28-second packet arrived after 553 ms. Phone delivery
was a complete utterance, so that test does not measure incremental first audio.
First observed phone preparation was 15.49 seconds; a cached load was 0.36 seconds.
The cached phone process footprint peak was 0.83 GB. Footprint is not complete
system residency: mapped clean pages and compiler/services need separate accounting.

Phone Instruments confirmed all 1,321 graph calls on ANE and no target GPU
intervals. The Mac's four synthesis scopes each contained 1,321 ANE predictions,
matching the expected graph count, with no target GPU intervals. Mac's Core AI
operation table did not provide per-call attribution; the phone capture provides
that finer check. Hardware intervals do not establish ALU or bandwidth occupancy.

Original FP32 numerical controls measured 0.28% global hidden-state relative RMS,
0.35% maximum across seventeen cached local positions, and 2.03% codec waveform
error. The reference encoder measured 0.000524% error and matched every reference
code; fourteen multilingual/normalization inputs matched native token IDs exactly.
Cohere recovered the expected words exactly from the phone output. This is a
controlled intelligibility check, not a multilingual speech-quality score.

Raw fixtures, audio and traces are retained in private scratch storage, outside Git. The public
[bundle](https://huggingface.co/coder543/moss-tts-nano-100m-glade) includes the runtime
metadata, tokenizer/tables, six Core AI assets, optional FP32 voice encoder and
licenses. The [exporter documentation](../../Models/MOSSNano/README.md) includes the
Swift/CLI interfaces and deferred optimization ideas.

`trace.py` gates inference on Instruments' recording-start notification and writes
the trace locally before archiving it, avoiding direct network-share trace writes.
