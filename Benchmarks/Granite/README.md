# Granite development and measurements

The runtime now lives in the `STTCoreAI` library at this repository's root.
Lexeme imports the sibling `../sttcoreai` package. The public audio-file CLI is
`swift run -c release sttcoreai`; the commands below include earlier diagnostic
harnesses retained for reproducibility. The production recording session supports
bounded 60-second chunks and optional Silero VAD, retaining every sample.


Work in progress: a native runtime and final-transcription integration are present;
device validation and input-length profiling are ongoing. See [RESULTS.md](RESULTS.md)
for measured results and their limits.

The source checkpoint is `ibm-granite/granite-speech-4.1-2b-nar` at
`a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2`. The model and IBM implementation are
Apache-2.0 licensed. Generated weights, traces, and audio fixtures belong outside
this repository. The scripts use the environment from Apple's `coreai-models` checkout.

## Pipeline

Audio features → Conformer → pooled CTC draft → acoustic Q-Former → 40-layer
bidirectional editor → final CTC collapse. CPU work is bounded feature extraction,
embedding lookup, insertion-slot construction, and collapse. Core AI graphs use
channels-first layout, explicit padding masks, and Neural Engine preference.
Preference alone does **not** establish hardware placement; verify with Instruments.

The vocabulary heads project only the positions needed for their transcript.
Vocabulary partitions return FP16 local indices and scores, avoiding large host
logit transfers. Indices in each 2,048-token partition are exactly representable.
The host resolves partition winners with the same first-index tie rule as argmax.

RMS normalization is rescaled before squaring to avoid FP16 overflow from sparse
activations above 8,000. The last editor MLP moves scaling into its down-projection
weights to avoid an overflowing intermediate result. Neither transformation clips
activations or changes the model's mathematical operation.

For INT8 editor weights, the MLP additionally divides its input by 256 and
multiplies its down-projection weights by 256. This exact power-of-two rescaling
preserves the product and per-channel quantized weight codes. Without it, the
M3 ANE produced infinities starting at editor layer 4 while quantized PyTorch
remained finite; per-layer probes verify the correction. This is numerical
range management, not clipping or a reduction in attention context.

Each call to the low-level Granite transcriber retains the entire supplied
audio and draft in one bidirectional editor context. The recording session
explicitly chunks long recordings before those calls, using a 60-second cap and
Silero probabilities when available. All original samples are retained. The initial 1,200-frame/512-position export
has a 24-second audio capacity and rejects oversized inputs explicitly. Exports
can also contain multiple named input capacities sharing their source weights.
The runtime selects the smallest fitting capacity and retains only the current
executable function for each stage. Padding does not divide the recording or
remove valid attention context. The initial shape capacity is an export limit;
independently, bundles must stay within the pinned checkpoint's configured 4,096
editor positions. Increasing shapes does not extend the learned context.

## Reusable tiles and the whole-recording experiment

`export_tiled.py` and `TiledNative.swift` experiment with longer recordings using
one length-independent weight bundle. Each Conformer layer uses neighboring
attention windows as halos, retaining the interior only after that layer. The
editor computes every query/key tile pair and combines softmax statistics in
FP32 on the host. This preserves full bidirectional attention; it is not
independent-utterance processing. Activation storage grows linearly with length,
while the editor's attention arithmetic remains quadratic.

The production library supports tiled-v1 bundles and keeps the 4,096-position
guard. The separate diagnostic `TiledNative.swift` can explicitly bypass that
guard, but the entire JFK recording **fails transcription**
at 16,142 positions. IBM's FP32 source editor also fails on the same input.
The [NLE paper](https://arxiv.org/html/2603.08397v1) describes enhanced training
with audio up to 120 seconds; runtime support for longer shapes is insufficient
to extend that learned capability. See the completed experiment in RESULTS.md.

```sh
xcrun swiftc -O -parse-as-library \
  Sources/STTCoreAI/*.swift \
  Benchmarks/Granite/TiledNative.swift -o /tmp/granite-tiled-native
/tmp/granite-tiled-native --self-test
/tmp/granite-tiled-native --model /path/to/fp16-tiled \
  --audio jfk_rice_16k.wav --warmup-audio jfk_rice_16k_20s.wav \
  --warmup-reference /path/to/reference-jfk-20/reference.json \
  --allow-context-extrapolation --runs 1 --output /path/to/full-jfk.json
```

For the separate, experimental pause-based full-file run:

```sh
python Benchmarks/Granite/make_pause_segments.py \
  --audio jfk_rice_16k.wav --output /path/to/segments.json
/tmp/granite-tiled-native --model /path/to/fp16-tiled \
  --audio jfk_rice_16k.wav --warmup-audio jfk_rice_16k_20s.wav \
  --warmup-reference /path/to/reference-jfk-20/reference.json \
  --segments /path/to/segments.json --runs 3 --output /path/to/segmented-jfk.json
```

All samples are retained in contiguous sections; each section resets editor
context. `compare_long.py` retains word differences against the published speech,
which is not a verified audio reference. `reference_long_editor.py` independently
checks IBM's FP32 editor on `--input-output` tensors. The older 60–80 and 90–120-second policies remain diagnostic experiments;
the production session uses the explicitly selected 60-second cap.

The working W8A16 tiled export uses `--encoder-tile 1200 --split-editor-files`
and the same 1,024-query/512-key tiles as FP16. Separate project/finish files hold
disjoint weights and avoid a beta compiler failure with multiple INT8 entry
points. Use a separate output directory from FP16. All input lengths reuse this
2.508 GiB bundle; no shape-specific copies are needed. See RESULTS.md for its
measured quality regression, latency, memory, and ANE trace. Its warmup does not
exactly match the FP32 reference; do not describe an unchecked warmup as passing
reference validation.

For hardware attribution, attach Instruments' Core AI and `os_signpost`
instruments during `--trace-delay 12`. The latter captures the public
`Lexeme.GraniteCoreAI` scopes even when Core AI's own metadata is redacted.
`analyze_signposts.py` pairs these scopes with ANE predictions and target GPU
intervals. Recorded timings include tracing overhead and are excluded from the
performance table.

`run_tiled.py` is retained for numerical diagnostics, not long-file performance.
On macOS 27.0 26A428, the Python Core AI bindings retain roughly one attention
output buffer per call, even without output readback and with explicit garbage
collection/autorelease scopes. `probe_memory.py` reproduces this growth. The
equivalent native `MemoryProbe.swift` stays bounded over 401 calls. Native
benchmarks stop if client footprint exceeds 4 GiB or free local storage drops
below 4 GiB; process memory excludes external driver allocations.

For example, these flags export 12-, 24-, and 60-second audio capacities and
four editor capacities in each asset:

```sh
python export_pipeline.py --checkpoint /path/to/checkpoint --output /path/to/bundle \
  --precision fp16 --frame-buckets 600 1200 3000 --position-buckets 256 512 1024 2048
```

Use `--precision w8a16` for weight-only INT8. Full-model placement and storage
must be verified at the exported capacities; the shared-weight editor-layer probe
does not establish those properties for every stage or length.

## Production runtime benchmark

```sh
xcrun swiftc -O -g -parse-as-library Sources/STTCoreAI/*.swift \
  Benchmarks/Granite/ChunkedNative.swift -o /tmp/granite-tiled-native
python3 Benchmarks/Granite/run_clean.py /tmp/granite-tiled-native \
  --model /path/to/w8a16-tiled-ane --audio /path/to/mono-16k.wav \
  --warmup /path/to/short.wav --runs 3 --output /path/to/results.json
```

Add `--compute hybrid` to compare encoder tile overlap on GPU/ANE, or
`--vad /path/to/silero-bundle` to include Silero boundary selection. Keep these
comparisons separate. Do not run model timings alongside compilation, tests or
other model jobs. `--trace-delay 15` leaves an attach window after preparation
and warmup. Trace targets should use `run_clean.py` so credential environment
variables do not enter Instruments metadata. Raw traces are not Git artifacts.

## Validation and timing

- `reference.py`: CPU FP32 IBM component execution, saving intermediate tensors.
  Its time includes loading and diagnostic work and is **not** a latency baseline.
- `probe.py`: source parity and individual Core AI component probes.
- `run_pipeline.py`: intermediate parity and separately warmed component timings.
  A sum of component medians is **not** an end-to-end runtime measurement.
- `export_pipeline.py`: FP16 and W8A16 Core AI exports; the failed W8A8 experiment
  remains reproducible but is excluded from Lexeme imports.
- `benchmark_reference.py`: IBM `model.transcribe`, including the frontend and
  transcript decoding, with synchronized PyTorch MPS work.
- `Sources/STTCoreAI`: native Swift frontend, runtime, and benchmark executable.
  Its timing includes host operations and complete transcription, excluding model
  loading and one warmup. Memory is sampled process physical footprint, not total
  system/driver memory.

W8A8 development has stopped: the measured gain was small and its transcripts
failed validation. Its retained experiment quantized convolution inputs and weights;
attention, normalization, residual arithmetic, embeddings, and graph boundaries
remained FP16. No further activation-quantization tuning is planned.

Run real-model jobs sequentially, with simulators shut down. Routine tests use
synthetic tensors and do not download or open model weights. Comparisons must use
identical audio and report checkpoint revisions, hardware, precision, warmups,
measured iterations, thermal state, outputs, and timing/memory boundaries.