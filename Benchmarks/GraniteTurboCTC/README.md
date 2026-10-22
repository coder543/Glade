# Granite Speech 5.0 TurboCTC experiments

This implementation is specialized for the 470M multilingual CTC checkpoint. It does
not run through Granite 4.1's acoustic projector/editor pipeline. The spectral
FFT, file reader, and lossless recording chunker are shared
utilities. TurboCTC owns its frontend framing/deltas, strided encoder blocks,
attention layout, self-conditioning, fused graph boundaries, and runtime.

Source: `ibm-granite/granite-speech-5.0-470m-turboctc`, revision
`1dd23f46f6d4e6eae2531982ba2e33220086dd97`, Apache-2.0.
Reference implementation: Transformers 5.16.1. Use a Core AI Python
environment with that version of Transformers and its dependencies; keep the
reference environment separate from existing NAR exports if versions differ.

The October 21 checkpoint supports English, French, German, Spanish, Portuguese,
Italian and Japanese, with native punctuation and capitalization. Its native
Swift decoder implements the checkpoint's SentencePiece-style replacement,
byte fallback, fusion and leading-space removal. Decoder fixtures retain the
original token IDs and expected results for all seven languages, malformed byte
runs and special tokens. Bundle metadata describes this decoding contract and
the supported languages; the source revision records provenance.

The [October qualification](multilingual-2026-10-21.md) records the new checkpoint's
accuracy, throughput, language smoke checks and device placement.

The September measurements below and in `RESULTS.md` describe the previous
English-only weights. They are historical controls, not qualification of the
multilingual checkpoint.

Generated model assets, raw diagnostic tensors, audio, and compiled caches must
remain outside the source repository. All inference commands are explicit;
routine `swift test` is model-free. Run exports, builds, and measurements
sequentially.

```sh
python Models/GraniteTurboCTC/export.py --checkpoint CHECKPOINT \
  --audio JFK_20S.wav --output BUNDLE --precision w8a16 \
  --preserve-conv-down --relative-attention fourier --window-batch 4 \
  --boundaries 0 16 --frames 3072 --no-split-glu --no-partition-head
swift build -c release --jobs 2 --product turboctc-coreai-bench
python Benchmarks/Granite/run_clean.py .build/release/turboctc-coreai-bench \
  --model BUNDLE --audio AUDIO.wav --output RESULT.json --chunks CHUNKS.txt \
  --encoder-concurrency 2
```

`--diagnostics DIRECTORY` materializes stage outputs for numerical investigation
and must be omitted from reported performance runs. `validate.py` compares those
tensors to quantized PyTorch authoring; export itself checks FP32 graph authoring
against the source implementation before conversion. Partial window masks and
the two floor-to-half subsampling operations preserve every valid output frame.
The frontend uses the source's ceil-to-pair framing, including delta channels.

The benchmark reports first/cached preparation separately. Warm timed runs include
the CPU frontend, all Core AI stages, and greedy CTC decoding. Input file decoding
and chunk planning are excluded. It writes the exact chunk plan consumed by the
native comparison; the native runtime receives identical samples and boundaries.
Process footprint excludes allocations held by system inference services.

Build the native comparison against **Lexeme's packaged framework**, not a
different upstream revision, from the Glade directory:

```sh
c++ -std=c++17 -O3 -DNDEBUG -arch arm64 \
  -I ../transcribe.cpp/include -I ../transcribe.cpp/examples/common \
  Benchmarks/GraniteTurboCTC/transcribecpp.cpp \
  ../transcribe.cpp/build/examples/common/libtranscribe-common-example.a \
  -F ../Lexeme/Packages/TranscribeCpp/Native/TranscribeCpp.xcframework/macos-arm64_x86_64 \
  -framework CTranscribe \
  -Wl,-rpath,/absolute/path/to/Lexeme/Packages/TranscribeCpp/Native/TranscribeCpp.xcframework/macos-arm64_x86_64 \
  -o /tmp/turboctc-transcribecpp-bench
/tmp/turboctc-transcribecpp-bench MODEL_Q8_0.gguf AUDIO.wav CHUNKS.txt NATIVE.jsonl
```

The selected export fuses all 16 layers, retains convolution output weights in
FP16, and has one 3,072-frame capacity. It uses combined GLU projections and
shares its final vocabulary projection weights with self-conditioning. Relative attention
uses the complete finite Fourier representation of the learned 255-offset
table for each 128-position window. Its projection constants remain FP16;
no offset or Fourier coefficient is truncated. The default runtime overlaps
two independent chunk predictions and preserves output order. Recording input
is bounded to eight chunks by default, with only two active predictions.
The measured results,
accuracy differences and rejected experiments are in [RESULTS.md](RESULTS.md).
ANE preference alone is not evidence of operator placement or arithmetic
utilization; the final full-file trace separately verifies ANE predictions.

On iPhone 15 Pro Max, the six-shape source logged an ANE compilation failure
and ran on the GPU. Selecting only its unchanged 3,072-frame graph prepared in
113.4 seconds and ran the full speech at a median 289×, with exact token and
chunk parity. A separate completed trace captured 21 unique ANE predictions
across all 21 stage calls and zero target-process GPU intervals. The first
single-shape preparation followed related graph tests, so underlying cache
reuse is not excluded. See [phone evidence](iphone-placement-2026-09-26.json).
Additional shape configurations require their own physical-device qualification.

For intact-clip accuracy, run `evaluate.py` sequentially with `--backend reference`,
`--backend coreai`, and `--backend cpp`, the same pinned `--manifest`, and distinct
output directories. Native backends also take `--executable`; `--model` denotes
the checkpoint, Core AI bundle or GGUF respectively. `compare.py` scores saved
JFK reports against the user's reference with both benchmark and Whisper
normalization. Do not compare runs with different chunk plans as a kernel-speed
measurement.

`Models/GraniteTurboCTC/package.py --source BUNDLE --output RELEASE --license LICENSE`
creates a fixture-free package with upstream attribution and Apache-2.0 text.
Neither export nor packaging publishes it. The Swift CLI
detects this bundle's format automatically; Swift clients construct
`TurboCTCModelBundle(directory:).makeTranscriber()` and pass that specialized
runtime to `STTRecordingTranscriber` for bounded whole-file transcription.

For a control export, use `--relative-attention gather`; the existing learned
table is then quantized as before unless `--preserve-relative` is specified.
`export_attention_probe.py` compares four distinct source blocks against an
independent Transformers oracle, then exports matched gather/FP16-table and
Fourier window-batch probes. Numerical checks precede conversion; native
placement, latency and transcript checks remain necessary. Full-file reports
and probe measurements are preserved in
[`fourier-optimization-2026-09-26.json`](fourier-optimization-2026-09-26.json).

The September 27 single-shape ablation qualified all four split-GLU / separate-head
combinations on the phone with exact full-recording token parity. Medians were
2.984 s (neither), 3.071 s (GLU only), 2.995 s (head only), and 2.973 s (both).
First observed loads of the three new variants were 95–104 s; related caches
were not demonstrably cold. None exceeded the 180-second rejection limit.
The selected default uses neither rewrite: speed is effectively tied, fewer
projection operations are needed, and shared CTC constants save about 17 MB.
A complete trace verifies all 21 calls contain ANE predictions, with no GPU
intervals. Both rewrites remain opt-in for compiler experiments.
[Full ablation record](iphone-ablation-2026-09-27.json).
