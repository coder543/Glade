# Granite development and measurements

Model authoring, reference execution and packaging are in
[`Models/GraniteNAR`](../../Models/GraniteNAR/README.md). This directory contains
benchmark drivers, diagnostics and measured results.

The runtime now lives in the `Glade` library at this repository's root.
Lexeme imports the sibling `../Glade` package. The public audio-file CLI is
`swift run --package-path GladeCLI -c release glade`; the commands below include earlier diagnostic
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
The runtime selects the smallest fitting capacity. The shared fused editor keeps
its configured functions ready for shape changes. Padding does not divide the recording or
remove valid attention context. The initial shape capacity is an export limit;
independently, bundles must stay within the pinned checkpoint's configured 4,096
editor positions. Increasing shapes does not extend the learned context.

## Shared shapes and whole-chunk export

The validated optimized W8A16 path uses five shared editor shapes, projector
linear operations over all positions, and a 3,200-frame whole-chunk encoder.
Its attention windows and chunk boundaries retain the earlier model semantics.
Whole-chunk bundles use `encoder_halo: 0` and support ANE scheduling only.
The 60-second recording policy leaves padding in the 64-second encoder graph;
zero-halo graphs must never be used as separate acoustic tiles within a chunk.

Starting from the corrected W8A16 fused-only bundle and existing 20-second FP32
reference fixtures, choose new output directories and run sequentially.
The `swiftc` recipes in this document date from the flat `Sources/Glade/`
layout; they do not cover the `CoreML/` and `Misaki/` subdirectories or the
C++ targets (`STTAccelerate`, `STTMFA`) and will not compile as written
against the current package. For current measurements use the SwiftPM bench
targets (`swift build --target granite-nar-coreai-bench`) or the physical
device harness in [`../Device/README.md`](../Device/README.md); treat the
recipes below as the historical record of how the quoted results were produced.

```sh
python Models/GraniteNAR/export_enumerated_editor.py \
  --checkpoint /path/to/checkpoint --base /path/to/fused-only \
  --output /path/to/shared-editor
python Models/GraniteNAR/export_wide_projector.py \
  --checkpoint /path/to/checkpoint --base /path/to/shared-editor \
  --reference /path/to/reference-jfk-20 --output /path/to/wide-projector
python Models/GraniteNAR/export_whole_encoder.py \
  --checkpoint /path/to/checkpoint --base /path/to/wide-projector \
  --audio /path/to/jfk_rice_16k.wav --output /path/to/whole-encoder \
  --frames 3200 --attention-window-batch 4 --layers 16
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/Glade/*.swift Benchmarks/Granite/{MemoryLog,AssetMemoryProbe,ChunkedNative}.swift \
  -o /tmp/granite-tiled-native
python Benchmarks/Granite/run_clean.py /tmp/granite-tiled-native \
  --model /path/to/whole-encoder --audio /path/to/jfk_rice_16k.wav \
  --warmup /path/to/jfk_rice_16k_20s.wav --runs 3 --output /path/to/results.json
```

Add `--vad /path/to/silero/coreai` for the CPU Silero path. Use
`record_placement.py` and `analyze_signposts.py` to verify execution, and
`score_reference.py` for the pinned benchmark WER. `GraphCalibration.swift`
validates the first encoder or projector graph against the exporters' FP32
oracles. `estimate_dense_work.py` estimates main encoder/editor arithmetic from
checkpoint shapes and actual benchmark shape counts; it is not a hardware
occupancy counter. Generated bundles link common assets for experiments;
`Models/GraniteNAR/package.py` creates a regular-file distribution without
copying diagnostic audio tensors.

### Full-model encoder padding comparison

`export_enumerated_encoder.py` adds 1,200/2,400/2,800/3,200-frame functions to
each encoder asset, sharing its weights. Metadata `encoder_tile_buckets` controls
whole-chunk encoder selection; `encoder_frames` still describes the projector.
The runtime chooses the smallest fitting encoder capacity and retains the
original valid mask, attention windows and chunk boundaries.

```sh
python Models/GraniteNAR/export_enumerated_encoder.py \
  --checkpoint /path/to/checkpoint --base /path/to/whole-encoder \
  --output /path/to/shared-encoder
python Benchmarks/Granite/benchmark_encoder_shapes.py \
  --binary /tmp/granite-tiled-native --model /path/to/shared-encoder \
  --audio /path/to/jfk_rice_16k.wav --warmup /path/to/jfk_rice_16k_20s.wav \
  --reference /path/to/validated-full-recording.json \
  --vad /path/to/silero/coreai --output /path/to/new-padding-comparison
```

The comparison prepares one runtime and warms the entire recording before six
timed passes: fixed/selected, selected/fixed, fixed/selected. Each pass also has
an excluded 20-second warmup. Fixed mode always selects 3,200 frames; selected
mode chooses the smallest fitting function from the same assets. All functions
remain loaded in both modes. The driver verifies every transcript token, chunk
boundary and consumed sample count against the reference. Lifetime memory peaks
include both policies and cannot distinguish their individual memory costs.

The optimized bundle already separates 16 encoder layers, 40 editor layers,
the projector and two heads into 59 `.aimodel` assets. An encoder-only export
reuses unchanged editor assets. This keeps source changes and compilation
independent; it does not guarantee that the OS retains every compiled program.

### Ahead-of-time size and preparation experiments

Query the target using the public `AIModel.deviceArchitectureName` API. For the
test M3 this is `h15g`. Compile only the intended architecture when measuring
download size; omitting `--architecture` builds multiple architectures.

```sh
python Benchmarks/Granite/measure_aot_size.py \
  --source /path/to/verified-shared-encoder-release \
  --work /path/to/local-aot-work --report /path/to/aot-report \
  --architecture h15g
```

This script expects the verified 59-asset release and its `SHA256.json`. It
records logical uncompressed bytes, source hashes, compiler logs and package
placement metadata. It retains only the first encoder/editor outputs by default;
other compiled outputs are measured then removed. A zero compiler exit code can
accompany an explicit offline ANE compilation failure. The script stops on that
failure unless `--measure-fallbacks` is explicitly supplied for a size diagnostic.
That option does **not** produce a validated ANE distribution. `--reuse-existing`
checks retained outputs' source hashes; preserve their original logs under the
report's `logs/` directory to retain failure diagnostics. Hardware placement and
numerical correctness still require a runtime test.

For a controlled comparison of graph fusion and separate assets, export two-
and four-layer encoder prefixes as described below, then run:

```sh
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/Glade/*.swift Benchmarks/Granite/EncoderFusion.swift \
  -o /tmp/granite-encoder-compilation
python Benchmarks/Granite/benchmark_encoder_compilation.py \
  --binary /tmp/granite-encoder-compilation \
  --manifests /path/to/prefix-2/manifest.json /path/to/prefix-4/manifest.json \
  --local-work /path/to/new-local-assets --output /path/to/new-results
```

All source assets are copied locally before timing. Four rounds alternate layer
count and fused/split preparation order. Each cache-cleared run is immediately
followed by a fresh-process cached run. Clearing uses only public
`AIModelCache.deleteEntry` in the diagnostic executable's cache namespace; it
does not force every lower-level system compiler cache cold. Preparation times
separate model creation from function loading. The same harness validates
real-speech outputs and measures inference after preparation. This is a prefix
comparison, not a full-model monolithic export or a test of simply repackaging
separate functions inside one container.

For bounded parallel preparation, use the same four-layer fixture with a
separate diagnostic executable:

```sh
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/Glade/*.swift Benchmarks/Granite/PreparationConcurrency.swift \
  -o /tmp/granite-preparation-concurrency
python Benchmarks/Granite/benchmark_preparation_concurrency.py \
  --binary /tmp/granite-preparation-concurrency \
  --manifest /path/to/prefix-4/manifest.json \
  --local-work /path/to/new-local-assets --output /path/to/new-results
```

One process uses a bounded Swift task group to prepare four independent assets
through public async `AIModel` calls, then loads each function. The driver runs
one, two and four concurrent requests in two reverse-order rounds, with public
cache clearing before each process. Processes remain sequential, and inference
begins only after all preparation completes. Per-asset intervals show whether
requests overlap; the concurrency setting does not measure internal compiler
thread count. Each run checks the FP32 oracle and must produce the same output
SHA256 as serial preparation. Client memory peaks exclude compiler-service and
driver allocations. Trace the resulting functions separately before drawing an
ANE performance conclusion. This experiment does not change production startup.

To investigate higher concurrency and memory, build the same Swift harness as
`/tmp/granite-preparation-scaling` and run `benchmark_preparation_scaling.py`
with the same four arguments. That driver prepares all 16 existing encoder
assets at each of 1/4/8/16 concurrent requests, in reverse-order rounds. It
executes the complete encoder afterward, propagates self-conditioning and
checks the final hidden/pool bytes against serial preparation. The first four
layers retain the FP32 oracle check. Preparation memory samples include client
footprint/resident bytes, compiler-service RSS, compression, pressure and swap.
Its automatic guards stop only the benchmark process group if memory pressure
rises, the available estimate falls below 2.5 GiB, new swapouts exceed 256 MiB,
swap use grows over 512 MiB, client footprint exceeds 2 GiB, compiler RSS grows
over 3 GiB within a sweep or exceeds 6 GiB total, or local storage falls below
12 GiB. It requires 4 GiB estimated
headroom before each case. The available estimate uses free, inactive and
speculative pages and is not a guarantee of allocatable memory; OS pressure
and swap are checked independently. Compiler services are never terminated.

Requested task count is not necessarily achieved concurrency. On this M3 the
default cooperative executor allowed only eight overlapping model
preparations even when sixteen tasks were requested. `--executor dispatch`
uses a public Swift `TaskExecutor` backed by a concurrent Dispatch queue;
`maximum_overlapping_loads` is calculated from the actual per-load timestamps.
The bounded task group remains the limit on independent model preparations.
This follows the public [task executor preference API](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0417-task-executor-preference.md),
without private runtime hooks or compiler-service controls.

For a shorter follow-up, use `--levels 4 8 16 --rounds 1` and supply the
already-validated serial output with `--reference-hash SHA256`. The default
performs both forward and reverse orders. `--reuse-local-work` verifies every
source file's hash before reusing local copies. Keep sweeps bounded: compiler
service RSS can remain elevated across processes and repeated compilations.
The report retains any safety stop, and interrupted cases are excluded from
completed timing and correctness results.

### Encoder queue and fusion experiments

`ChunkedNative.swift --encoder-batch N` bounds the number of encoder layers
enqueued before awaiting a device NDArray. It preserves intermediate projector
captures and does not copy tensors into Swift element arrays at those barriers.
The default remains 16. Use the balanced sweep to compare 1/4/8/16-layer queues:

```sh
python Benchmarks/Granite/benchmark_encoder_queue.py \
  --binary /tmp/granite-tiled-native --model /path/to/whole-encoder \
  --audio /path/to/jfk_rice_16k.wav --warmup /path/to/jfk_rice_16k_20s.wav \
  --reference /path/to/validated-full-recording.json --output /path/to/new-sweep
```

Each measurement starts a fresh process, excludes preparation and warmup, and
must match every reference token, chunk boundary and consumed sample count.
Peak memory is per-process lifetime attribution, including preparation/warmup.

The separate fusion probe compares an unchanged encoder prefix in two forms:
individual layer graphs chained through `ComputeStream`, and one fused graph.
Its assets are diagnostic only; they are not a complete model bundle.

```sh
python Models/GraniteNAR/export_encoder_fusion_probe.py \
  --checkpoint /path/to/checkpoint --base /path/to/whole-encoder \
  --layers 2 --output /path/to/encoder-prefix
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/Glade/*.swift Benchmarks/Granite/EncoderFusion.swift \
  -o /tmp/granite-encoder-fusion
python Benchmarks/Granite/run_clean.py /tmp/granite-encoder-fusion \
  /path/to/encoder-prefix/manifest.json /path/to/encoder-prefix-results.json
```

Both paths use the same real-speech tensors and W8A16 policy, including FP16
Conformer convolution output weights. Every output is checked against an FP32
oracle or bit-matched to a verified output. Timing includes completed NDArray
availability and excludes host element readback/oracle checks. A faster prefix
still requires a full-model transcript check and a placement trace before
changing the production encoder.

To test shared encoder shapes independently, export the first-layer probe and
run the generic shape harness. The output directory must be new:

```sh
python Models/GraniteNAR/export_encoder_shapes_probe.py \
  --checkpoint /path/to/checkpoint --base /path/to/whole-encoder \
  --output /path/to/encoder-shapes
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/Glade/*.swift Benchmarks/Granite/ShapeProbe.swift \
  -o /tmp/stt-shape-probe
python Benchmarks/Granite/run_clean.py /tmp/stt-shape-probe \
  /path/to/encoder-shapes/manifest.json /path/to/encoder-shapes/results.json
```

The four public converter entry points share identical first-layer weights.
All cases retain the same 1,000 valid frames; only padding changes. The probe
validates FP32 authoring equivalence and the active output at every capacity.

The relative-projection probe compares the original window groups with
projections combined across windows, or across both windows and heads. Variants
use separate assets to isolate compiler fallbacks. Compare only the two ANE
variants for clean timing; interleaving the GPU-fallback case can confound the
following ANE call with device-transition costs.

```sh
python Models/GraniteNAR/export_encoder_relative_probe.py \
  --checkpoint /path/to/checkpoint --base /path/to/whole-encoder \
  --output /path/to/relative-probe
python Benchmarks/Granite/run_clean.py /tmp/stt-shape-probe \
  /path/to/relative-probe/manifest.json /path/to/relative-probe/ane-only.json \
  --functions windowed,hoisted
```

Rebuild `ShapeProbe.swift` using the command above. Cases rotate order every
iteration, and every output is checked against FP32. Omit `--functions` when
tracing all three variants. If a previous specialization's underlying ANE
program is missing, `--rebuild-cache` explicitly deletes just the selected
assets' public cache entries before loading. Compilation remains excluded from
inference timings. This probe did not justify a production graph change.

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
  Sources/Glade/*.swift \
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
`Lexeme.STTCoreAI` scopes even when Core AI's own metadata is redacted.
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

For memory diagnosis, add `--memory-log /path/to/memory.jsonl`. This samples
public task/rusage counters every 20 ms and records model initialization,
function loading, network boundaries, shape replacement and unloading.
Use `--active-shapes` to compare selected-shape residency with macOS's default
all-shapes policy. `--boundaries-from /path/to/reference.json` fixes every audio
boundary to an existing full-file report for a controlled inference comparison;
that mode omits VAD/chunk-search work and is not the normal end-to-end benchmark.
Logs are diagnostics, with separate client and neural ledgers; they are not
total-system RAM measurements. Timing with memory logging is instrumented.

`--probe-asset /path/to/editor_0.aimodel --memory-log /path/to/probe.jsonl`
isolates one editor layer's load, repeated predictions, small/large/small shape
changes, and release. It also supports the shared `encoder_0.aimodel` asset.
`--probe-settle` adds 20-ms waits after each prediction to distinguish transient
host allocations from retained resources. It checks finite outputs and hashes
across repetitions; this synthetic-input test does not establish ASR accuracy.
Summarize logs with `analyze_memory.py LOG... --output SUMMARY.json`.

If the benchmark's underlying ANE cache no longer loads, `CacheWarmup.swift`
repairs failed assets through the public cache API with four preparations at a
time. Build/run it under the **same executable name** as the benchmark, then
restore the benchmark binary and take measurements in a fresh process. It does
not clear valid entries or change production preparation. Preserve both logs;
neither a partial repair nor a mixture of cache hits and misses is a cold-load
benchmark. Keep compilation, inference and other model jobs sequential.

```sh
xcrun swiftc -swift-version 6 -O -g -parse-as-library Sources/Glade/*.swift \
  Benchmarks/Granite/{MemoryLog,AssetMemoryProbe,ChunkedNative}.swift -o /tmp/granite-tiled-native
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

`--editor-dispatch host` disables the asynchronous editor path for a controlled
comparison. A bundle with equal 1,024-position key/query tiles can keep a complete
editor sequence on `ComputeStream`; longer sequences still use exact tiled
attention. `export_tiled.py --stage attention --keys 1024` exports the weightless
attention graph; update `key_tile` in the experiment bundle metadata and reuse
the other assets. Do not publish symlinked scratch bundles as downloadable models.

`BackendParity.swift` and `prepare_backend_parity.py` compare identical inputs
across CPU/ANE/GPU, including simultaneous versus serial execution. CPU executes
the exported quantized graph, not the original unquantized checkpoint. The
original W8 encoder has a large ANE-specific numerical discrepancy in its
convolution module; `--preserve-conv down` is now the default export workaround,
validated numerically and on the full JFK recording. `probe_encoder_numerics.py` exposes internal boundaries to localize
that discrepancy; diagnostic outputs can themselves alter compiler optimization.

`EditorDispatch.swift` and `export_fused_editor.py` compare host round trips,
asynchronous chaining, and a fused editor-layer graph. To extend fusion through
all 40 editor layers in the full recording benchmark:

```sh
python3 Models/GraniteNAR/export_fused_editor.py --checkpoint /path/to/checkpoint \
  --bundle-base /path/to/corrected-w8a16-key1024 --output /path/to/fused-bundle \
  --fused-only --positions 1024
```

This replaces each layer's three chained calls with one fused call when the
complete editor context fits 1,024 positions. The recording runner splits and
retries only chunks whose actual CTC draft exceeds that capacity. The 59-graph
bundle has no fallback editor weights or separate attention graph. It is
**not one graph containing all 40 layers**.
The older `--separate-fallback-assets` diagnostic retains a tiled editor for
longer direct chunk calls, duplicating its weights; the packaging helper rejects
that prototype. Omitting both options exports shared-weight entrypoints, which minimize
source size but currently fail ANE-preferred loading for this W8 export on the
tested Core AI beta. Full-recording results belong in `RESULTS.md`, separately
from the one-layer microbenchmark.

The separate [public API investigation](COREAI_APIS.md) tests a dynamic fused
Granite layer and multiple fixed sizes sharing one asset. It covers actual
runtime shape specialization on ANE, its first-use costs, and public controls
for compilation, layouts and scheduling. These probes do not change the
production bundle's 1,024-position editor shape.

`--eager-shared-quantization --with-tiled-entrypoints` tests a second shared-weight
export route using one quantized Python module. It also exports successfully but
fails ANE-preferred loading on the tested beta; it is a diagnostic, not a working
distribution alternative.

The runtime loads only the active editor implementation, avoiding ANE resource
exhaustion from retaining both. Add `--transition-reference ORIGINAL_BUNDLE` to
the native benchmark with a recording of at least 80 seconds to check real
20s/80s/20s path transitions and compare the 80-second final token IDs with the
original runtime. This mode checks correctness and returns without throughput
measurements.

`--editor-batch N` in `ChunkedNative.swift` limits the number of editor layers
enqueued before awaiting a runtime NDArray. It retains device tensors without
Swift element-array copies and defaults to 40. Treat other values as explicit
memory/latency experiments until measured.
The value 1 also emits per-layer signpost scopes for placement diagnosis; those
scopes nest inside the editor scope and must not be summed as independent time.
`--rebuild-editor-layers 36,37` explicitly invalidates only the named fused layers'
public ANE-preferred cache entries before preparation. This was used to remove
GPU fallbacks cached during an earlier resource-exhaustion incident. It is not a
normal transcription option and does not change the exported graph or weights.

`export_padding.py` exports scratch fused-only variants with identical common
assets. The 20-second JFK fixture has 285 valid editor positions; the measured
288/448/576 capacities approximate 20/30/40 seconds at that fixture's token rate,
not guaranteed duration limits. `benchmark_padding.py` runs the intact clip in
forward and reverse capacity order with separate warmup, loading, and inference
times. It asserts one chunk and zero capacity retries for every timing sample.
`ChunkedNative --inspect-editor` reports the actual CTC/audio position counts;
`--boundaries-from RESULT_JSON` replays the exact segment ranges from another run.

`GraphCalibration.swift` measures individual graphs, checks every completed
output, and emits placement signposts. `export_compute_reference.py` creates
dense FP16 convolution chains with orthogonal weights and an independent FP32
oracle using the same FP16-rounded weights. This calibration uses public Core AI
APIs; its operation rate is a workload measurement, not an ALU occupancy counter.
`analyze_signposts.py --process-name stt-graph-calibration` selects its GPU events.

`record_placement.py --trace /tmp/run.trace -- COMMAND...` attaches Core AI,
Neural Engine, Metal and signpost instruments after the native benchmark warms
up. Optional `--telemetry /path/to/ane-telemetry` adds a read-only IOReport sampler,
built with `xcrun clang -O2 -fobjc-arc -framework Foundation
Benchmarks/Granite/ane_telemetry.m -o /tmp/ane-telemetry`. Those private telemetry
APIs are research tooling and are never linked into the Swift library. Their
whole-engine energy and histogram channels are not per-operator ALU counters.

Materialize a scratch export before importing it into Lexeme. This resolves
experiment symlinks into ordinary files without changing the source bundle:

```sh
python3 Models/GraniteNAR/package.py --source /path/to/validated-bundle \
  --output /path/to/new-distribution-bundle --silero /path/to/silero-bundle
```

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
- `Sources/Glade`: native Swift frontend, runtime, and benchmark executable.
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
