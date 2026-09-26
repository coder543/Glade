# Granite Speech 5.0 TurboCTC experiments

This implementation is specialized for the 470M English CTC checkpoint. It does
not run through Granite 4.1's acoustic projector/editor pipeline. The spectral
FFT, byte-level decoder, file reader, and lossless recording chunker are shared
utilities. TurboCTC owns its frontend framing/deltas, strided encoder blocks,
attention layout, self-conditioning, fused graph boundaries, and runtime.

Source: `ibm-granite/granite-speech-5.0-470m-turboctc`, revision
`286456107c8ba1161f5c22dfe85466402c88333b`, Apache-2.0.
Reference implementation: Transformers 5.16.0. Use the `coreai-models` Python
environment with that version of Transformers and its dependencies; keep the
reference environment separate from existing NAR exports if versions differ.

Generated model assets, raw diagnostic tensors, audio, and compiled caches must
remain outside the source repository. All inference commands are explicit;
routine `swift test` is model-free. Run exports, builds, and measurements
sequentially.

```sh
python Models/GraniteTurboCTC/export.py --checkpoint CHECKPOINT \
  --audio JFK_20S.wav --output BUNDLE --precision w8a16 \
  --preserve-conv-down --boundaries 0 16 --frames 512 1024 1536 2048 2560 3072
swift build -c release --jobs 2 --product turboctc-coreai-bench
python Benchmarks/Granite/run_clean.py .build/release/turboctc-coreai-bench \
  --model BUNDLE --audio AUDIO.wav --output RESULT.json --chunks CHUNKS.txt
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
different upstream revision, from the sttcoreai directory:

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
FP16, and shares six capacities across one set of weights. The measured results,
accuracy differences and rejected experiments are in [RESULTS.md](RESULTS.md).
ANE preference alone is not evidence of operator placement or arithmetic
utilization; the final full-file trace separately verifies ANE predictions.

For intact-clip accuracy, run `evaluate.py` sequentially with `--backend reference`,
`--backend coreai`, and `--backend cpp`, the same pinned `--manifest`, and distinct
output directories. Native backends also take `--executable`; `--model` denotes
the checkpoint, Core AI bundle or GGUF respectively. `compare.py` scores saved
JFK reports against the user's reference with both benchmark and Whisper
normalization. Do not compare runs with different chunk plans as a kernel-speed
measurement.

`Models/GraniteTurboCTC/package.py --source BUNDLE --output RELEASE --license LICENSE`
creates a fixture-free package with upstream attribution, Apache-2.0 text and
SHA256 checksums. Neither export nor packaging publishes it. The Swift CLI
detects this bundle's format automatically; Swift clients construct
`TurboCTCModelBundle(directory:).makeTranscriber()` and pass that specialized
runtime to `STTRecordingTranscriber` for bounded whole-file transcription.
