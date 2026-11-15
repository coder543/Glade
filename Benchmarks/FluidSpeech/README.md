# Fluid Speech Pro: complete-model port and runtime comparison

November 14, 2026. Glade preserves the complete 629,125,766-parameter model,
including its 2,117,632-parameter FrameCleaner. The default native distribution
uses W8 encoder weights, FP16 graph tensors, six four-layer encoder assets and a
batched ANE TDT decoder. The [export instructions](../../Models/FluidSpeech/README.md)
describe the finite-input masks and Swift interface.

Verbatim and Clean are separate bundles. Clean merges the trained rank-32 LoRA
adapter and predictor/joint adjustments before export. Both have the same graph
topology and operations; applications prepare the selected bundle. This avoids
adding adapter operations to the specialization graph. Each 30-second bundle is
806.4 MB; the 15-second comparison bundle is 782.2 MB, excluding its verification
manifest. These are complete distributions, including host decoder sidecars.

## Mac comparison

MacBook Pro, M5 Max: 18 CPU cores, 40 GPU cores, 16 Neural Engine cores, 64 GB
unified memory. macOS 27.2.1 (26B8132), Xcode 27.2 (27B52), Automatic power mode.
Release native throughput builds have coverage instrumentation disabled.

All rows below consume identical, frozen, contiguous cuts of at most 15 seconds:
two cuts for the 20-second excerpt and 82 cuts for the complete 1,095.320125-second
JFK Rice speech. Every original sample is retained. Each case has one complete
warmup and three measured passes; the table reports medians. Timers start from
preloaded PCM and include the published frontend, encoder, greedy TDT decoder
and result assembly. Model loading, input-file reading, planning, warmup,
report writing and unloading are excluded. No separate aligner is requested.

| Runtime / configuration | 20-second RTFx | Full-speech RTFx | Full WER |
| --- | ---: | ---: | ---: |
| Glade W8, two encoder requests, up to 32 decoder lanes | 170.1× | 488.1× | 2.30% |
| Glade W8, serial chunks and one decoder lane | — | 114.4× | 2.30% |
| Publisher Core ML W8, CPU + ANE allowed | 247.6× | 300.9× | 2.30% |
| Publisher MLX, default BF16 compute | 169.2× | 189.1× | 2.30% |
| Publisher MLX, linear INT8 / BF16 | 191.4× | 211.0× | 2.34% |
| Publisher MLX, FP32 control | — | 224.1× | 2.30% |
| Publisher GGUF Q8_0, Metal | 178.9× | 194.7× | 2.30% |
| Publisher ONNX FP32, CPU | 68.9× | 66.5× | 2.61% |
| Publisher ONNX W8, CPU | 34.3× | 37.5× | 2.61% |

Glade's long-recording advantage depends substantially on scheduling: bounded
encoder concurrency and batched prediction across independent chunks. Its
serial control is slower than the publisher's Core ML path. Core ML also has
lower latency on this short excerpt. These measurements do not establish that
one compiler is universally faster.

The Core ML runner uses the publisher-recommended **altic-dev FluidAudio fork**,
not a release of the upstream FluidInference repository. Its preprocessor is
CPU-only and other models allow CPU + ANE. MLX explicitly selects the GPU;
ONNX uses only CPUExecutionProvider with default thread settings. GGUF uses
parakeet.cpp's Metal backend through its public PCM C API, with the model loaded
once. Weight precision and compute precision are recorded separately.

The GGUF checkpoint **omits FrameCleaner**, as does the publisher's plain
Transformers Safetensors checkpoint. The GGUF result therefore uses a reduced
architecture, not just different quantization. It completed all warm and measured
passes with stable transcripts, then asserted during process-static Metal
teardown. The original report and teardown log are retained together. Its good
result on one recording does not establish that the omitted block is unnecessary.

## Default 30-second bundles

The default quiet-boundary policy uses 43 contiguous chunks for the full speech.
The Mac's longer context changes the workload from the matched 15-second table.

| Mode | M5 Max | iPhone Duo | iPhone 15 Pro Max |
| --- | ---: | ---: | ---: |
| Verbatim | 447.9× | 481.7× | 307.3× |
| Clean | 447.7× | 471.4× | 307.5× |

The Duo is A20 Pro with 12 GB nominal unified memory, running iOS 27.3
(24C5037i). The 15 Pro Max is A17 Pro with 8 GB, running iOS 27.2 (24B119).
Both phones used the same Release app binary and the public recording API, whose
timer additionally includes bounded WAV conversion and chunk planning. Their
cuts match the corresponding Mac cuts and their consumed sample counts cover
the complete recording. Retain this timing-scope difference when comparing
device speeds. Duo Verbatim passes remained at nominal thermal state and Clean
at fair. All primary 15 Pro Max passes remained nominal; a 90-second
post-preparation settling period was excluded from the clock. Optional window
controls that reached serious thermal state are retained in an AITracker
diagnostic dataset outside the primary throughput matrix.

The FP32 MLX controls on the same 30-second cuts reached 238.8× in Verbatim and
236.2× in Clean. Its published clean adapter is stored in FP16 and cast to FP32
for merging; the native exporter instead merges the original FP32 NeMo adapter
before encoder quantization. The default-BF16 Clean control reached 202.3×.
Clean Glade output matched the normalized FP32 clean reference exactly over the
entire speech on all three devices. These are conversion-agreement results;
comparing edited output against a word-for-word human reference would conflate
intended edits with errors.

## Preparation and placement

First observed preparation is recorded separately from warmed inference. No
global caches were cleared. The two native modes have equivalent preparation
costs; loading both is not required to use either one.

| Mode | First Mac | Cached Mac | First Duo | Cached Duo | First 15 Pro Max | Cached 15 Pro Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verbatim, 30 seconds | 34.5 s | 0.07 s | 82.5 s | 0.12 s | 53.2 s | 0.19 s |
| Clean, 30 seconds | 35.1 s | 0.07 s | 83.9 s | 0.18 s | 53.2 s | 0.17 s |

The publisher Core ML path's first observed preparation was 6.5 seconds on this
Mac, with a further 0.09-second inference warmup. Its lower startup cost is a
material tradeoff. Different frameworks' first-load caches were not reset into
an identical cold state, so this is an observed startup comparison.

A separate instrumented Mac run captured 594 ANE hardware predictions: exactly
one for each of the 301 subsampling/encoder calls, plus 293 decoder predictions
inside the two decoder batches. No GPU intervals belonged to the target process.
The diagnostic used encoder concurrency one to make temporal attribution clear;
its timing is excluded from the throughput table.

The Duo trace contains 1,188 ANE-framework evaluation calls across warmup and
measurement and no target GPU intervals. Its hardware-interval table is empty
on this iOS build, and its compiler manifest format is not recognized by the
cache inspector. This is backend-invocation evidence, not a measurement of
hardware utilization. Overlapping encoder scopes do not provide unique per-stage
attribution. An empty hardware table is not evidence of CPU fallback.

The 15 Pro Max trace exposes 594 unique hardware intervals, with ANE activity
inside every acoustic scope and 293 predictions inside the decoder batches.
Two intervals overlap acoustic scopes, so per-call ownership is not unique.
There are no target GPU intervals. Its traced timing is excluded from the table.

## Accuracy and provenance

WER uses whisper-normalizer 0.1.15's EnglishTextNormalizer and jiwer 4.0.0 against
the shared 2,220-word normalized reference. At matched 15-second cuts, Glade,
Core ML and default MLX each have 51 errors. At 30 seconds, Glade Verbatim has
54 errors (2.43%) and the independent FP32 MLX reference has 55 (2.48%). This
single English recording is a conversion check, not a general accuracy ranking.
One 10.2-second FLEURS French test utterance also matched its 19-word reference
on Mac in both modes and on Duo in Verbatim; it is a multilingual smoke test.

The equivalent authoring FP32 graph has 0.0011% relative RMS encoder error
against the strict NeMo tensor mapping on the calibration fixture. The compiled
W8 projected encoder has 5.89% relative RMS difference from the publisher's FP32
MLX output on the 20-second fixture. The two independent FP32 implementations
are themselves not bit-identical; fixed-feature controls and transcript checks
are retained rather than claiming exact numerical equality across runtimes.

The original NeMo inventory verifies 629,125,766 primary learned parameters,
27,526,400 separately stored clean-adapter parameters, and 82,472 fixed buffers.
The merged Clean graph retains the same primary parameter count. Source/archive
hashes, inventories, effective metadata, runtime policy, complete outputs,
individual repetitions and placement exports are stored in AITracker. Memory
methods differ between harnesses; process RSS, task footprint and MLX allocation
counters must not be added or ranked as identical total resident memory.

| Source / runtime | Revision or version |
| --- | --- |
| NeMo checkpoint | `46027a3bffc5817ce8f9b29add0a062610134a90` |
| Core ML bundle | `3b9d38a93d606f84011e5a0a669b7ea146375a22` |
| MLX bundle | `aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0` |
| ONNX bundle | `fa588e9f87f1b9ad0ca2e2d8f7eaf84dc3803581` |
| GGUF bundle | `fee970d9ac83f6d236632d39b67cbec12f5a9020` |
| Publisher FluidAudio fork | `386f7195670b77f2954c7ee143ec63fcb50b6c3b` |
| parakeet-mlx / MLX | 0.7.0 / 0.32.4 |
| onnx-asr / ONNX Runtime | 0.12.0 / 1.32.0 |
| parakeet.cpp | `2eac2e77d9c7ef8899f7a86a46e693ac5ac1a5cd` |

## Reproduction

Build the native harness in Release with coverage disabled:

```sh
xcodebuild -scheme parakeet-coreai-bench -configuration Release \
  -destination platform=macOS -derivedDataPath .build \
  CLANG_ENABLE_CODE_COVERAGE=NO CLANG_COVERAGE_MAPPING=NO build
.build/Build/Products/Release/parakeet-coreai-bench \
  --model DISTRIBUTION_15S --audio SPEECH.wav --runs 3 \
  --chunks cuts.txt --output glade.json
```

The native harness writes the exact cuts. Pass those same cuts to the controls:

```sh
swift build -c release --package-path Benchmarks/FluidSpeech/FluidAudioReference
Benchmarks/FluidSpeech/FluidAudioReference/.build/release/FluidSpeechReference \
  --model COREML_DIRECTORY --audio SPEECH.wav \
  --chunks cuts.txt --output coreml.json
python Benchmarks/FluidSpeech/python_reference.py --backend mlx \
  --model MLX_DIRECTORY --audio SPEECH.wav --chunks cuts.txt --output mlx.json
```

`python_reference.py` also supports `--mlx-bits 8`, `--mlx-dtype fp32`,
`--clean-mode`, `--backend onnx --onnx-quantization fp32|int8`, and
`--backend gguf --model MODEL.gguf --cpp-library LIBRARY.dylib`.
Use separate, pinned Python environments for authoring and publisher runtimes.
The reference environment used Python 3.12, parakeet-mlx 0.7.0, MLX 0.32.4,
onnx-asr 0.12.0, ONNX Runtime 1.32.0, whisper-normalizer 0.1.15 and jiwer 4.0.0.
Use `summarize.py` to score saved reports without invoking a model.
