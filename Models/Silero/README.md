# Silero VAD on Core AI

Exports the 16-kHz network from Silero's official JIT checkpoint at revision
`5cd7945676eb32225748052e2e6a0580e4686a08`. Source:
[snakers4/silero-vad](https://github.com/snakers4/silero-vad/tree/5cd7945676eb32225748052e2e6a0580e4686a08).
The separately published tinygrad safetensors at that revision contain different
weights, so this export uses the JIT checkpoint for both weights and reference.

Download `src/silero_vad/data/silero_vad.jit` and `LICENSE` from that revision to
an external source directory. With Apple's `coreai-models` Python environment:

```sh
../coreai-models/.venv/bin/python Models/Silero/export.py \
  --source /path/to/silero-source --output /path/to/silero-bundle \
  --audio /path/to/mono-16k-validation.wav
```

The resulting bundle contains `metadata.json` and `silero.aimodel`. Keep the
upstream MIT license with any distributed model. Pass the directory using CLI
`--vad`, or instantiate `SileroVAD(directory:)`. CPU-only execution is the
default: this small recurrent network is dominated by accelerator overhead.
`computePolicy: .ane` remains available for explicit placement experiments.
Lexeme also imports an optional
`silero/` subdirectory inside a Granite bundle and uses it automatically.

Convolutions process the configured number of consecutive frames together
(16 by default, eight in the public live bundle). The LSTM remains sequential
within that graph, and hidden/cell state persists across calls. Each 512-sample
frame receives its original 64-sample preceding context. Only the final incomplete
batch is padded; padded probabilities never influence chunk boundaries.

The exporter checks Float32 numerical parity against the official JIT model,
then checks Core AI FP16 probabilities against the same reference over speech,
silence and seeded noise. Threshold agreement is a conversion check, not a
speech-detection accuracy benchmark. The ANE-preferred export was measured to
use both ANE and GPU. On the M3, full-file VAD over 1,095 seconds of audio took
0.639 seconds with Core AI CPU-only versus 5.151 seconds with the ANE preference
(one run each, excluding preparation, including audio reads and probability
collection). This is not a comparison against hand-tuned CPU libraries.

The [public live bundle](https://huggingface.co/coder543/silero-vad-coreai)
uses eight frames per call, preserving the original 32 ms decisions and state.
The Swift `batchSampleCount` property exposes its buffering latency.
`STTSpeechActivity` provides sample-based onset/offset hysteresis independently
of the neural model; applications can consume raw probabilities instead.
`STTAudioBufferConverter` provides stateful mono 16 kHz conversion with public
AVFoundation APIs, including a final drain for resampler history. Neither the
VAD nor its audio conversion requires FluidAudio.
