# Parakeet TDT–CTC 110M

Specialized Core AI implementation of
[NVIDIA's Parakeet TDT–CTC 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m),
with selectable TDT and CTC decoding from one shared encoder. The English
checkpoint is licensed CC-BY-4.0; the conversion does not retrain it.

## Architecture and export

The original NeMo checkpoint has 114.6 million parameters: a 17-layer,
512-wide FastConformer with eight attention heads, an 80-bin frontend,
a one-layer 640-wide LSTM predictor, and separate TDT and CTC heads.
The vocabulary contains 1,024 pieces plus blank. TDT also predicts five
duration classes. Both modes return native token and word timings on the
80 ms encoder grid.

The published Fast profile uses one 192-position encoder shape and contiguous
15-second chunks. Quality uses 1,504 positions and fixed cuts up to 120 seconds. Full attention and the complete relative-position table are preserved
within each chunk; the chunk size is a runtime policy, not the source model's
maximum context. The source uses full-context attention and supports much
longer inputs. Source comparisons use the exact same cuts to isolate conversion
error from context changes.

Three assets share weights across decoding modes:

- `subsampling.aimodel`: the source's 80-bin, eightfold subsampling frontend.
- `encoder.aimodel`: all 17 Conformer blocks fused with the TDT acoustic
  projection and CTC argmax. Returning IDs avoids transferring CTC logits.
- `decoder_batch.aimodel`: one-layer TDT predictor/joint, with independent
  16/32/64/128-lane functions sharing weights. CTC never loads this asset.

W8A16 compresses learned encoder matrices while preserving sensitive convolution
outputs and relative-position projections in FP16. The TDT graph is FP16;
CPU decoding uses the original FP32 predictor. The runtime processes up to four
independent encoder requests concurrently and uses CPU TDT decoding for batches
of at most two chunks, where accelerator dispatch costs more than the work.
Larger TDT batches use the ANE. These scheduling choices live in `runtime.json`.
Both acoustic heads execute in the shared encoder graph, so changing mode does
not require another encoder specialization.

```sh
python Models/Parakeet110M/export.py \
  --checkpoint /path/to/extracted-nemo-checkpoint \
  --audio /path/to/reference.wav \
  --output /path/to/new-bundle --accurate-silu

swift run --package-path GladeCLI -c release glade asr recording.wav \
  --model /path/to/bundle --decoding tdt --json
swift run --package-path GladeCLI -c release glade asr recording.wav \
  --model /path/to/bundle --decoding ctc --json
```

Authoring needs `coreai_torch`, its quantization tools, PyTorch, Transformers,
SentencePiece, NumPy and SoundFile. `validate_recording.py` additionally needs
RapidFuzz. The Swift runtime has no Python or Transformers dependency.

Longer-context experiments use `--chunk-seconds`, `--frames` and
`--relative-attention sinusoidal`. Tested pairs are 30 seconds/384 positions,
60 seconds/768 positions and 120 seconds/1,504 positions. These are separate
single-shape bundles, not additional functions in the default download.
The sinusoidal option retains all 256 original positional frequencies and full
attention. Its basis width stays at 512 rather than growing with the sequence
length as the short-shape Fourier representation does. Both representations
are checked against the original FP32 relative attention before export.
The [shape comparison](../../Benchmarks/Parakeet110M/README.md#larger-encoder-shapes)
shows an accuracy/speed tradeoff on the full Moon speech; the 15-second default
remains the fastest tested bundle.

```swift
let bundle = try ParakeetHybridModelBundle(directory: modelDirectory)
let tdt = try bundle.makeTranscriber(mode: .tdt)
let ctc = try bundle.makeTranscriber(mode: .ctc)
```

For a strict CPU diagnostic, construct `ParakeetHybridTranscriber` with
`decoderPlacement: .cpu` and `encoderSpecialization: .cpuOnly`. Both encoder
graphs then exclude accelerators, and the TDT decoder runs on the host.
The default remains ANE-preferred encoding with automatic TDT scheduling.

Use the regular recording API for arbitrary-length audio. A direct transcriber
call accepts audio that fits its shape. The CLI selects TDT unless another mode
is specified by the bundle or `--decoding`.

## Qualification

Source revision: `431a349f3051ab85c22b9b7a2741b5fe77065665`.
The independent FP32 oracle strictly maps the original NeMo parameters into
Transformers modules; it is not a benchmark of NVIDIA's NeMo runtime. It uses
the original CTC head, deterministic source frontend, and greedy decoders.

Before quantization, the authored encoder's relative RMS error was 0.00060%
against that oracle, with identical CTC frame IDs on the export fixture.
The native frontend's relative RMS error was 0.000067%. The W8A16 projected
encoder error was 1.75%; the native TDT fixture retained every source token.
Complete-recording checks cover both heads, every audio sample, repeated-run
token stability, and finite, ordered native timings within chunk boundaries.
Boundary validity does not establish human-annotated word-boundary accuracy.

See [Mac/iPhone performance and accuracy](../../Benchmarks/Parakeet110M/README.md)
for measurements and their limits. Mac and iPhone qualification passed;
the [published repository](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-glade)
contains Fast and Quality profiles plus compiled Core ML bundles under
`coreml-macos/`, `coreml-ios/`, and `coreml-watch/`. These use the same qualified
source graphs and host CPU TDT decoding. `CoreMLHybridTranscriber` loads the
compiled graphs directly and supports TDT and CTC decoding.

Use `Models/Distribution/package.py --profile fast|quality` to strip Core AI
compiler source locations and preserve the profile's original scheduling.
Compile authoring graphs with `xcrun coremlcompiler compile` for the intended
platform and deployment target 27.0. `package_coreml.py` validates the compiled
graphs' public input/output metadata and copies `.mlmodelc` directories with
the host sidecars and CPU+ANE/concurrency4 policy. Device specialization still
happens when Core ML loads these distributions.
See [MODEL_CARD.md](MODEL_CARD.md) for the published performance, specialization
and attribution information.
