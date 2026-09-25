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
`--vad`, or instantiate `SileroVAD(directory:)`. Lexeme also imports an optional
`silero/` subdirectory inside a Granite bundle and uses it automatically.

Convolutions process 16 consecutive frames together. The LSTM remains sequential
within that graph, and hidden/cell state persists across calls. Each 512-sample
frame receives its original 64-sample preceding context. Only the final incomplete
batch is padded; padded probabilities never influence chunk boundaries.

The exporter checks Float32 numerical parity against the official JIT model,
then checks Core AI FP16 probabilities against the same reference over speech,
silence and seeded noise. Threshold agreement is a conversion check, not a
speech-detection accuracy benchmark. Verify placement with Instruments; the
Swift runtime's ANE preference alone is not proof of placement.
