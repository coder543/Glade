# Public Core AI shape and execution APIs

Investigated on September 25, 2026: Xcode 27.0 (27A266a), macOS 27.0
(26A428), M3, coreai-torch 0.4.2 and coreai-core 1.0.0b2. Shipping code must
use public Apple APIs. The later full-model follow-up now uses shared static
editor functions and whole-chunk encoder streaming in the Swift library.

## Swift runtime versus graph authoring

The installed public Swift interfaces and Apple's documentation expose
`AIModel(contentsOf:options:)`, cached-model bookmarks, `InferenceFunction`,
`NDArray`, and `ComputeStream`. I found **no public Swift API for constructing
an arbitrary operation graph or dispatching an ANE matrix kernel directly from
tensors without a previously authored model asset**. `NDArray` provides storage
and views; it is not an eager ANE tensor-math library. The publicly re-exported
compiler module does not add a Swift graph builder in this SDK.
The installed public MPSGraph device header also exposes only the Metal device
type, not an ANE device constructor.

Apple does provide Python graph authoring without PyTorch. Its documented flow
still serializes an `AIProgram` into an `.aimodel` for the runtime to execute.
This development tool is distinct from an on-device Swift graph-construction
API. Apple's custom-kernel facility targets Metal/GPU, not programmable ANE
kernels. No private ANE entry points or bytecode editing are needed here.

Sources: [Core AI graph authoring](https://apple.github.io/coreai-torch/main/coreai-core/tutorials/construct-a-graph.html),
[Meet Core AI](https://developer.apple.com/videos/play/wwdc2026/324/),
[advanced authoring](https://developer.apple.com/videos/play/wwdc2026/325/).

## A dynamic asset can specialize for runtime shapes on ANE

The absence of a Swift graph builder does **not** require padding every input
to one fixed shape. Apple's documented default for a dynamic function optimizes
each new input shape. Setting `expectFrequentReshapes = true` instead chooses
its generic dynamic execution path. That flag should be measured, not assumed
to improve ANE execution. See [specialization and caching](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching).

`export_shape_probe.py` exports a small dense four-convolution FP16 model.
The dynamic asset accepts 288, 448 and 576 positions. Its trace has 90 ANE
predictions and zero target GPU intervals with ordinary specialization. With
`expectFrequentReshapes = true`, the same test has zero ANE predictions and 90
GPU intervals. All outputs pass the independent FP32 oracle. The small probe
initially loaded a separate function handle for each test case; the Granite
experiment below explicitly reuses one function handle across alternating sizes.

`export_dynamic_editor.py` then applies the public conversion flow to **the
actual first fused W8A16 Granite editor layer**, including attention, RoPE,
normalization and feed-forward work. One 35,785,610-byte asset accepts a dynamic
position dimension. `ShapeProbe.swift` alternates input sizes on one loaded
`main` function and checks every prediction against the existing FP32 oracle.
The inputs are the same real-speech embeddings as the padding experiment.

The four padded sizes 288/448/576/1,024 all pass at relative RMS error 0.00285849.
Each of 120 traced calls contains an ANE prediction. There are also 120 small
target GPU intervals, totaling approximately 2.18 ms across the run; their
specific operation is not established. This is predominantly ANE execution,
**not a zero-GPU result**. First calls in this initial traced process cost about
0.97–1.32 seconds per shape, separately from the 0.779-second initial load.
Subsequent calls are much faster. This demonstrates a public runtime shape path,
not a proven performance win or a full-model dynamic implementation.

The additional `granite-exact.json` test uses **285 positions with no padding**
and alternates that input with the four padded sizes. All 150 calls pass and
contain ANE predictions; 150 small GPU intervals total 3.55 ms. Its clean
timings are summarized in [RESULTS](RESULTS.md#public-api-runtime-shape-experiment).

## Multiple fixed functions can share the weights

The public Python `AIProgram.set_static_shape_config` API annotates a dynamic
graph with finite shape configurations. Core AI exposes named static functions
after specialization. These names have the original graph name as a prefix;
for example, configuration `positions_288` becomes `main_positions_288`.

The same real W8A16 layer with four enumerated sizes takes **35,846,529 bytes**,
only **60,919 bytes more** than the dynamic source. Its inspected public Core AI
cache takes about 35.95 MB and shares its weight payload across four functions.
All 120 traced calls pass numerically with ANE predictions and zero GPU intervals.
Private driver caches and resident memory are excluded from that storage audit.
This succeeds where the older mixed fused/project/finish entrypoint experiment
failed; those earlier errors are not evidence that all W8 multi-function assets
are unsupported.

Source-weight sharing does not make every extra compiled shape free. Every
shape still has a program and associated preparation/cache costs. The one-layer
experiment does not establish the cost of 60 shapes through all 40 layers.
The subsequent five-shape, 40-layer experiment adds only 4.70 MB to editor source
storage but takes 17.9 minutes for initial preparation in its benchmark process.
Full-model results are in [RESULTS](RESULTS.md#shared-shapes-and-whole-chunk-encoder).

## Other public controls worth measuring

### Resource ownership and memory accounting

Apple documents that an `InferenceFunction` owns weights and intermediate
buffers, and can allocate additional buffers for concurrent calls. An `AIModel`
being small or a source asset sharing weights does not establish that prepared
functions have a small working set. Dropping a Swift tensor does not necessarily
release intermediate storage retained by an inference function. The public
`outputViews` API lets callers supply output storage; it does not expose a
shared allocator for every internal ANE temporary.

Use current public `task_info(TASK_VM_INFO)` ledgers in addition to lifetime
peaks. Apple's published XNU `proc_pid_rusage` implementation fills V6's
`ri_neural_footprint` from **neural_nofootprint_total**, not from the neural
ledger included in ordinary application footprint. In the measured Mac runs,
neural allocations appear in this no-footprint ledger; on the tested iPhone,
they appear in `ledger_tag_neural_footprint` and are included in app footprint.
Report both categories explicitly. Do not add unrelated lifetime peaks or
compare an iPhone app-footprint number directly with a Mac client-only number.
Neither is a total-system allocation inventory.

Sources: [InferenceFunction ownership](https://developer.apple.com/documentation/coreai/inferencefunction),
[Apple XNU resource accounting](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_resource.c),
[Apple neural-ledger tests](https://github.com/apple-oss-distributions/xnu/blob/main/tests/vm/neural_footprint.c).

### Execution and deployment controls

- `InferenceFunction.encode` and `ComputeStream` chain graphs using asynchronous
  values. The production editor already uses them to avoid per-layer readback.
- Descriptor-provided preferred strides, preallocated output views, and buffer
  interoperability can reduce conversions and allocations. Merely slicing an
  input view does not change the computation of a fixed-shape graph.
- `coreai-build compile` produces architecture-specific `.aimodelc` assets.
  This moves substantial compilation to the developer's machine; device-side
  executable generation still remains. The subsequent M3 size sweep found
  offline ANE failures in 57 of the 59 production assets, despite a successful
  FP16 control. It is not yet a working distribution path for this Granite
  bundle; see [the AoT measurements](RESULTS.md#ahead-of-time-compilation-on-m3).
- The public cache API supports explicit specialization, cache inspection,
  invalidation, persistence and bookmarks. A persistent cached model can replace
  the source download locally, but an OS update still invalidates specialization.

Sources: [lower-level inference APIs](https://developer.apple.com/videos/play/wwdc2026/324/),
[ahead-of-time compilation](https://developer.apple.com/documentation/coreai/compiling-core-ai-models-ahead-of-time),
[cache management](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching).

The full-model experiments have encountered cached `AIModel` assets whose
underlying ANE programs fail to load. The runtime catches that failure, deletes
the affected public cache entry and retries specialization. Logs show successful
recovery progressing through unchanged editor layers; this can add many minutes
to preparation even for an encoder-only change. The cause of the missing ANE
programs has not been established. A later cached relaunch can still be fast.
The public `.persistent` cache policy is a separate candidate to test, not an
implemented fix or proof of the cause. Apple documents default cache purging
under storage pressure or source changes; persistence still cannot survive OS
invalidation. The later AoT investigation above also does not establish a fix
for runtime cache retention.

### Preparation scope in the public API

The iOS 27.0 public SDK and current `SpecializationOptions` documentation expose
compute-unit selection and `expectFrequentReshapes`, but no function-name filter
or compilation optimization-level control. `AIModel(contentsOf:options:)` and
`AIModel.specialize` accept a model URL, not an individual function name.
`loadFunction(named:)` operates on the resulting model. Consequently, deferring
some `loadFunction` calls does not establish that their static shapes will avoid
initial specialization. In the previous Mac probe, almost all preparation time
was inside `AIModel` initialization, not function loading.

The production export already calls `program.optimize()`, and the tiled loader
constructs one `AIModel` per asset before loading its named functions. It prepares
64 encoder shapes, 200 editor shapes, and three other functions. Source-weight
sharing does not remove the work of specializing those functions. The public
dynamic-shape path measured above can defer shape-specific work, but its full
model performance, correctness and iPhone placement have not been established.

The existing cache-recovery path retries a failed model load once after deleting
that asset's public cache entry. Asset-level elapsed time includes that retry;
it cannot on its own distinguish ordinary specialization from recovery. The
progress callback now also emits retry events with the original error; the
initial iPhone run predates that additional diagnostic. A controlled preparation
comparison should report initialization, function loading
and recovery separately, and compare identical layer weights with one versus
several shapes before drawing a full-model conclusion.

Sources: [specialization options](https://developer.apple.com/documentation/coreai/specializationoptions),
[specialization and caching](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching).

Reproduce with `export_shape_probe.py`, `export_dynamic_editor.py`,
`ShapeProbe.swift`, `run_clean.py`, `record_placement.py`, and
`analyze_signposts.py --process-name stt-shape-probe`. Compile the Swift probe
with `Sources/STTCoreAI/CTC.swift`. Keep source models, tensor fixtures, traces
and runtime caches outside Git. Raw experiment reports are under
`public-shape-probe/` in the scratch artifact root.

For the real-layer experiment, after generating the padding fixtures:

```sh
python3 Benchmarks/Granite/export_dynamic_editor.py \
  --checkpoint /path/to/checkpoint --padding-root /path/to/padding-sweep \
  --output /path/to/new-shape-probe
xcrun swiftc -swift-version 6 -O -g -parse-as-library \
  Sources/STTCoreAI/CTC.swift Benchmarks/Granite/ShapeProbe.swift \
  -o /tmp/stt-shape-probe
python3 Benchmarks/Granite/run_clean.py /tmp/stt-shape-probe \
  /path/to/new-shape-probe/granite-exact.json /path/to/exact-results.json
```

Use `granite-enumerated-multi.json` to compare the shared static functions.
For placement, wrap the same command in `record_placement.py`. Timing reports
retain first calls separately from subsequent alternating calls.
