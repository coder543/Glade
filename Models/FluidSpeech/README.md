# Fluid Speech Pro

FluidVoice's complete model is a 24-layer, 1,024-channel FastConformer with a
two-layer, 640-channel TDT predictor and an 8,192-piece multilingual tokenizer.
It descends from Parakeet V3/Ultra and adds FrameCleaner: a 2,117,632-parameter
residual block between subsampling and the first Conformer layer. The complete
verbatim model has 629,125,766 parameters. It supports the publisher's 25 European
languages, including English. Audio is mono 16 kHz. The checkpoint contains no
Ultra VAD head.

The source is licensed CC-BY-4.0. Retain its LICENSE and NOTICE with every bundle:
“Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and
Moondream Parakeet Ultra.”

## Export

Use an isolated Python environment with `requirements.txt`. Keep source weights,
generated models and recordings outside Git:

```sh
python Models/FluidSpeech/download.py --output CHECKPOINT
python Models/FluidSpeech/export.py --checkpoint CHECKPOINT --output BUNDLE \
  --audio CALIBRATION_16K_MONO_WAV
python Models/Distribution/package.py --source BUNDLE --output DISTRIBUTION \
  --preserve-runtime
```

The downloader resolves one HF snapshot, checks the original NeMo archive's
SHA-256 and verifies every SentencePiece ID against the checkpoint's HF tokenizer.
The strict loader accounts for every original parameter. The HF Transformers
Safetensors and GGUF conversions omit FrameCleaner and are unsuitable as
complete-model numerical oracles.

The default bundle uses W8 weights/FP16 activations, six four-layer encoder
assets, an ANE TDT decoder, two concurrent encoder requests and contiguous
quiet-boundary chunks of up to 30 seconds. Staging the encoder preserves full
bidirectional attention within each chunk. It changes neither context nor
receptive field. This is an offline recognizer; FrameCleaner itself looks seven
subsampled frames ahead. Greedy TDT follows the upstream default, with duration
choices 0–4 and at most ten emitted symbols per frame.

For a comparison against the publisher's fixed 15-second Core ML model, export
with `--frames 192 --chunk-seconds 15`. The 30-second default uses 384 encoder
positions. Other capacities must explicitly fit their recording policy.

Export `--mode clean` to merge the trained clean-mode adapter into a separate
bundle. `--mode verbatim` selects the original behavior. No original checkpoint
files are changed or duplicated. The merge includes both encoder LoRA updates
and predictor/joint bias changes. Each resulting bundle carries its mode in
`transcription_style`; Swift exposes it as `bundle.transcriptionStyle`.

The graph size and operations are identical between modes. Each mode has its own
specialization cache, prepared only when the application loads that bundle.
Switching modes requires loading the other bundle, rather than another text
processing pass. Applications can download one or both. Clean-mode recognition
is a different task from verbatim transcription; edits to fillers/repetitions
must not be scored as conversion errors merely because they differ from a
word-for-word reference.

## Finite-input semantics

The NeMo frontend appends a zero mel frame. FrameCleaner sees the resulting
physical subsampling extent, which can be one frame longer than the valid extent
the Conformer consumes. Its input mask must follow the LayerNorm/down projection
and precede the 15-tap depthwise convolution; otherwise the down-projection bias
creates false future frames. The exported mask is distinct from all three valid
subsampling masks. Metadata declares this convention, and Swift validates the
graph signatures before loading.

The equivalent FP32 rewrite is checked during every export. Model-free tests
exercise padded boundaries, nonzero projection biases, and exact clean-adapter
merging. Independent FP32 captures use the publisher's complete MLX model:

```sh
python Models/FluidSpeech/qualify.py --backend torch --checkpoint CHECKPOINT \
  --audio SHORT_WAV --output torch.npz
# Run in the publisher MLX environment with its downloaded Python wrapper:
python Models/FluidSpeech/qualify.py --backend mlx --checkpoint MLX_CHECKPOINT \
  --audio SHORT_WAV --output mlx.npz
PYTHONPATH=Models python -m unittest FluidSpeech.test_encoder
```

## Swift and CLI

No Python is needed in an application. The standard recording API handles
preparation, bounded audio reading, chunk planning, batching and ordered output:

```swift
let bundle = try ParakeetModelBundle(directory: modelDirectory)
let recording = try STTRecordingTranscriber(runtime: bundle.makeTranscriber())
try await recording.transcribe(fileURL: audioURL) { segment in
  print(segment.text)
}
```

The CLI accepts a local complete distribution through
`glade asr recording.wav --model DISTRIBUTION`. The shared catalog offers
`fluid-speech-pro-clean` and `fluid-speech-pro-verbatim`, with separate
`clean/` and `verbatim/` downloads from
[the published bundle repository](https://huggingface.co/coder543/fluid-speech-pro-glade).

See [the backend comparison](../../Benchmarks/FluidSpeech/README.md) for measured
performance, accuracy, preparation times and format differences.
