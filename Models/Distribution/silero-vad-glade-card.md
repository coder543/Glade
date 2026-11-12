---
license: mit
library_name: coreai
tags:
- glade
- voice-activity-detection
- core-ai
- apple-silicon
---
# Silero VAD for Glade

Converted model assets and runtime configuration for Glade.

The official Silero 16 kHz VAD converted for Glade using Apple Core AI APIs on macOS 27 and iOS 27. The bundle batches eight consecutive 32 ms frames (256 ms), while preserving the original 128-dimensional LSTM state and 64-sample audio context across calls.

Use **CPU-only** specialization for this small recurrent model. Each input audio tensor has shape `[8, 1, 1, 576]`, containing the preceding 64 samples and current 512 samples for each frame. `h` and `c` are `[1, 128, 1, 1]`. Outputs are `probability`, `next_h` and `next_c`. All tensors use FP16. Begin a new recording with zero states and context; do not reset between updates. Buffer incomplete batches until more audio arrives; zero-pad only the final batch and discard padded probabilities.

On an M3 MacBook Air, CPU-only specialization took 0.10 seconds. Processing 688 frames (22.0 seconds including validation silence and noise) took 0.024 seconds, excluding preparation and file I/O. Compared with the official FP32 JIT checkpoint, mean probability error was 0.00081, maximum error 0.01681, and no decisions differed at the 0.5 threshold in this test. These are conversion checks, not a speech-detection accuracy benchmark.

`metadata.json` defines the batch and state conventions. Hugging Face provides checksums for downloadable files in each repository snapshot. No ahead-of-time compiled assets are included.

Source: [snakers4/silero-vad](https://github.com/snakers4/silero-vad/tree/5cd7945676eb32225748052e2e6a0580e4686a08), revision `5cd7945676eb32225748052e2e6a0580e4686a08`. Weights originate from the official `silero_vad.jit`, not a third-party conversion. The original MIT license is included.

## M5 Max performance

MacBook Pro with M5 Max (18-core CPU, 40-core GPU, 64 GB), macOS 27.2.1,
High Power mode; measured November 9, 2026. Three warm measured passes after
one complete warmup, using the native Release Glade benchmark harness.

The native `vad-coreai-bench` harness processes all samples of the complete
1,095.3-second JFK recording, delivering preloaded PCM in one-second pieces.
CPU-only execution, preserving recurrent state between pieces: **0.618 seconds
(1,773.3× RTFx)**. The timer includes inference, host copies and probability
aggregation; loading, reset, warmup, audio reading and output writing are excluded.
The padded final batch is flushed and padded probabilities are discarded.
This is speech-activity processing, not transcription or a new accuracy study.
