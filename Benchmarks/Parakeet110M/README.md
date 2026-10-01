# Parakeet TDT–CTC 110M

Published [Core AI and Core ML bundles](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-coreai)
from NVIDIA's original [Parakeet TDT–CTC 110M checkpoint](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m).
Both Core AI profiles support TDT and CTC with native word timings. The selected
configurations are fixed 15-second Fast (144.7 MB) and 120-second Quality
(149.7 MB); the portable Core ML bonus is 141.3 MB.

## Published package verification

Final packaged Mac medians, including bounded file reading, chunk planning,
frontend, predictions, decoding and native timing construction. Three full
passes after a separate warmup; preparation and serialization excluded.

| Profile / mode | 20-second excerpt | Full Moon speech | Full RTFx |
| --- | ---: | ---: | ---: |
| Fast CTC | 19.3 ms | 0.613 s | 1,787× |
| Fast TDT | 73.3 ms | 0.684 s | 1,602× |
| Quality CTC | 115.3 ms | 1.172 s | 935× |
| Quality TDT | 127.5 ms | 2.354 s | 465× |

The packaged Core AI graphs preserve their operation counts and signatures and
reproduce the original qualified Mac tokens, text and chunk boundaries exactly.
Core ML source packages and their host sidecars are copied byte-for-byte.
See [publication-2026-10-01.json](publication-2026-10-01.json).

The final Quality package on iPhone 15 Pro Max takes 1.362 s CTC (804×) and
2.839 s TDT (386×), with 123.5/136.3 ms short-recording medians. First observed
preparation is 64.62 s, with subsequent cached loads about 0.06–0.08 s. All
three passes retain every sample and repeat their own tokens exactly. The
phone differs from the Mac by 15 normalized CTC word edits / 12 TDT edits;
WER is 3.33% CTC / 3.02% TDT, versus 3.06% / 2.93% on Mac. Peak sampled
attributed footprint is about 348 MB CTC / 738 MB TDT. A complete phone TDT
trace covers all ten subsampling and encoder calls plus its decoder, with
902 unique ANE prediction intervals and zero target-process GPU intervals.
Concurrent scopes can enclose the same hardware interval, so per-stage counts
are not additive. This is placement evidence, not hardware utilization.

The following original qualification measurements provide the separate
framework, CPU-only and Watch controls. Their graph math is unchanged by
publication packaging; the final Mac package was remeasured above.

## Cross-device comparison

Complete **18 min 15 s “We choose to go to the Moon”** speech, with 15-second
cuts and four concurrent acoustic requests. These are three-run medians after
a separate 20-second warmup. Timing includes bounded audio reading, chunking,
frontend, predictions, decoding, native timing construction and ordered delivery;
model preparation and report serialization are excluded. The Mac was remeasured
through the public recording API to match the device timing scope.

Best measured runtime for each device and decoding mode:

| Device | CTC | TDT |
| --- | ---: | ---: |
| M3 MacBook Air | **1,803× · Core AI** | **1,668× · Core ML** |
| iPhone 15 Pro Max | **1,565× · Core AI** | **1,291× · Core AI** |
| Apple Watch Ultra 4 | **263× · Core ML** | **244× · Core ML** |

Both framework implementations, in RTFx (audio seconds per inference second):

| Device | Framework | CTC | TDT |
| --- | --- | ---: | ---: |
| M3 MacBook Air | Core AI | 1,803× | 1,581× |
| M3 MacBook Air | Core ML | 1,727× | 1,668× |
| iPhone 15 Pro Max | Core AI | 1,565× | 1,291× |
| iPhone 15 Pro Max | Core ML | 1,270× | 1,192× |
| Apple Watch Ultra 4 | Core AI | Unavailable | Unavailable |
| Apple Watch Ultra 4 | Core ML | 263× | 244× |

Core ML uses the **same source graphs and runtime on all three devices**:
CPU+ANE compute policy, one loaded instance per stage, four public async prediction
requests, and a bounded refill queue of eight chunks. Frontend and TDT decoding
run on the CPU and overlap other chunks' acoustic work. Core AI uses the
qualified runtime's automatic TDT policy, which selects its batched ANE decoder
for this recording. This is a comparison of the implemented runtimes; decoder
placement and scheduling are not held identical between frameworks. The Core ML
TDT result has a small lead on this Mac, while Core AI leads both iPhone modes.

All repetitions retain all 17,525,122 samples and reproduce their own tokens,
text and boundaries. Mac and iPhone Core ML transcripts match exactly. The Watch
differs by one CTC word and one TDT punctuation mark; its normalized WER is
4.55% CTC / 4.14% TDT, versus 4.50% / 4.14% on Mac and iPhone. Core AI also scores
4.50% / 4.14%, though equal WER does not imply identical text. The framework
compressors/backends are qualified separately.

A complete iPhone Core ML TDT trace contains 74 subsampling and 74 encoder calls,
148 ANE predictions, and zero target-process GPU intervals. The capture succeeded
on its first launch; its initial analysis needed correction to read the renamed
process from trace metadata and recognize Core ML's graph-specific prediction
labels. Existing Core AI placement captures and Watch encoder controls are
described below. Device timing runs remain in the foreground at nominal thermals;
the new Mac CLI does not record thermal state. See the
[cross-device receipt](frameworks-2026-10-01.json) for individual runs, load times,
memory, exact source graph hashes and validation.

## M3 MacBook Air

October 1, 2026; 16 GB RAM, macOS 27.0.1, Release build. Three-run medians after
preparation and warmup, on JFK's **“We choose to go to the Moon”** speech.
Inference includes features, encoding, decoding and native timing assembly.
Audio reading, chunk planning and model preparation are excluded.

| Mode | 20-second excerpt | Full 18 min 15 s | Full-recording RTFx | Sampled peak memory |
| --- | ---: | ---: | ---: | ---: |
| TDT | 66.5 ms | 0.667 s | 1,642× | 566 MB |
| CTC | 17.0 ms | 0.577 s | 1,899× | 480 MB |

Memory is the peak simultaneous client footprint plus attributed accelerator
allocations outside that footprint, sampled every 10 ms. It includes the Mac
benchmark's preloaded audio; uncharged driver/compiler memory is not measured.
These are inference peaks, not compiler peaks or a theoretical model minimum.

TDT defaults to CPU decoding for at most two chunks, where it avoids accelerator
dispatch overhead, and to batched ANE decoding for larger inputs. The shared
encoder always prefers ANE. In an earlier matched decoder comparison, forced
ANE decoding took 180 ms on the short excerpt versus 77 ms with CPU decoding;
the full recording took 668 ms with ANE decoding versus 984 ms with CPU decoding.
The table uses the selected automatic policy and the final buffer handling.
CTC performs argmax inside the encoder graph and collapse on the host, with no
recurrent predictor loaded.

The first observed preparation components were 1.07 seconds for subsampling,
15.82 seconds for the encoder, and 0.56 seconds for the TDT decoder: about
17.5 seconds in total. They were recorded in two processes, rather than one
isolated cold-start trial. Subsequent complete preparation took approximately
30 ms for TDT and 16–35 ms for CTC. Underlying Apple cache reuse is opaque.

Separate complete timed traces captured 148 acoustic call scopes in each mode
(two calls for each of 74 chunks). CTC produced 148 ANE predictions; TDT produced
282, including its decoder. Neither trace contained GPU intervals for the
benchmark process. The Core AI operation table was empty on this toolchain, so
placement was checked with public runtime signposts and hardware intervals.
Concurrent acoustic scopes overlap: their contained hardware durations cannot
be summed as per-layer costs. Placement is not ALU or bandwidth utilization.

An initial concurrent CTC implementation intermittently returned an all-zero
token buffer when its other encoder output went unread. Per-request output
buffers supplied through Core AI's public `outputViews` API removed the observed
failure. Fifty consecutive full-recording repetitions then reproduced every
token across all 3,700 chunks. Serial encoding and reading both implicit outputs
also passed the diagnostic controls. This establishes the observed fix, not a
complete explanation of the framework's internal allocation behavior.

### Larger encoder shapes

A separate five-run sweep on the same Mac tests whether larger chunks improve
weight reuse. These timings exclude diagnostic tensor readbacks and use the
same four-request encoder concurrency and automatic TDT decoder policy. Each
bundle has one input shape and preserves full attention. The three larger
exports use the exact original 256-frequency sinusoidal basis, avoiding the
sequence-dependent basis width of the short-shape Fourier representation.

| Chunk duration | Encoder positions | CTC time | TDT time | CTC WER | TDT WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 s | 192 | 0.572 s | 0.661 s | 4.50% | 4.14% |
| 30 s | 384 | 0.613 s | 0.722 s | 4.37% | 3.92% |
| 60 s | 768 | 0.736 s | 0.906 s | 3.78% | 3.47% |
| 120 s | 1,504 | 1.105 s | 2.349 s | 3.06% | 2.93% |

The 15-second control repeated after the sweep takes 0.575 s CTC and 0.660 s
TDT. Larger inputs do not improve throughput in this implementation: full
attention grows with context, and TDT has fewer independent utterances to
decode in parallel. The median TDT decoder stage grows from 85 ms at 15-second
cuts to 1.24 s at 120-second cuts under the current policy. The especially large
increase at 120 seconds warrants a separate decoder investigation if this
long-context bundle is pursued; encoder chunk size alone does not explain all
of the end-to-end cost. The CPU/ANE speed ratio by itself is not a measurement
of arithmetic intensity or saturation.

Each shape reproduces its own tokens across all five runs. Exact-cut FP32
source WER is 3.96%/4.46% (TDT/CTC) at 30 seconds, 3.38%/3.78% at 60 seconds,
and 3.02%/3.33% at 120 seconds. Longer context helps on this recording, but
neither that gain nor occasional lower WER after quantization establishes a
broad accuracy benefit. The original 15-second bundle remains the default.

The 120-second CTC capture contains 40 acoustic call scopes, covering its
separate-chunk warmup and complete timed pass, with 40 ANE predictions and zero
target-process GPU intervals. Every acoustic scope contains ANE activity;
overlapping scopes prevent additive per-stage hardware attribution.

Runtime download size grows from 145.5 MB to 150.5 MB across these candidates.
Sampled attributed inference peaks are 481–512 MB for CTC and 564–998 MB for
TDT; these include the benchmark's preloaded audio. First observed acoustic
preparation is 22.7 s, 56.0 s and 56.9 s for the 30/60/120-second bundles,
excluding the separately prepared decoder. These are observed new-bundle
loads, not cache-cleared cold-start comparisons. See the
[shape receipt](chunk-shapes-2026-10-01.json) for individual runs, source checks
and memory scope. The selected 120-second Quality shape has since passed
iPhone qualification, recorded above. The 30/60-second experiments and all
longer-context Watch paths remain unqualified.

## iPhone 15 Pro Max

Release build on iOS 27.0.1 (24A446), nominal thermals, low-power mode off.
Three-run medians include bounded file reading, chunking, features, inference,
decoding and transcript delivery. Preparation and report serialization are
excluded, so the timing scope is broader than the Mac table.

| Mode | 20-second excerpt | Full 18 min 15 s | Full-recording RTFx | Sampled app footprint |
| --- | ---: | ---: | ---: | ---: |
| TDT | 69.3 ms | 0.849 s | 1,291× | 323 MB |
| CTC | 21.6 ms | 0.700 s | 1,565× | 281 MB |

First complete TDT preparation took **19.19 seconds**: subsampling 1.48 s,
encoder 17.09 s, and decoder 0.60 s. The CTC launch reused the same encoder
specialization. Subsequent short-run preparation took 120 ms for TDT and
91 ms for CTC. The harness verified all 16 runtime files before the initial
full-recording passes and kept the phone awake during testing.

Every measured short and full run matched the Mac's token IDs, text, consumed
samples, and chunk boundaries. Separate Instruments-owned launches captured
all 74 subsampling calls, 74 encoder calls, and the decoder scope in each mode:
282 ANE predictions for TDT, 148 for CTC, and zero target-process GPU intervals.
The cached-plan reader could not classify two assets on the phone; execution
was established by hardware capture. All timed runs stayed in the foreground.

Memory uses 50 ms sampling. On this device, attributed neural memory is already
inside the app footprint and must not be added again. It excludes uncharged
external driver/compiler allocations. See the [iPhone receipt](iphone15pro-2026-10-01.json).

### iPhone CPU-only control

The identical bundle also runs with `SpecializationOptions.cpuOnly` for both
acoustic graphs and host CPU decoding. No TDT decoder graph is loaded. The same
four concurrent encoder requests, 15-second cuts, timing scope and three-run
median apply; CPU TDT uses batches of at most 32 chunks. All runs remained in
the foreground with nominal thermals and low-power mode off.

| Mode | 20-second excerpt | Full 18 min 15 s | Full-recording RTFx | Sampled app footprint |
| --- | ---: | ---: | ---: | ---: |
| TDT CPU-only | 88.9 ms | 2.046 s | 535× | 231 MB |
| CTC CPU-only | 51.5 ms | 1.700 s | 644× | 194 MB |

The ANE runtime is approximately 2.4× faster on the complete recording.
First observed CPU preparation took 3.33 seconds; subsequent preparations took
41–47 ms. CPU and ANE compilation use separate specialization options.

Each CPU mode reproduced its own tokens and boundaries across all repetitions.
TDT's normalized words match the ANE transcript; CTC differs by eight normalized
word edits. Their total error counts remain 92 and 100 respectively, matching
the ANE counts. Equal WER does not imply bit-identical backend computation.
See the [CPU receipt](iphone15pro-cpu-2026-10-01.json).

## Apple Watch Ultra 4

The standalone STT Core AI Benchmark runs both heads on Apple Watch Ultra 4 (Watch8,1) with
watchOS 27.0.1. This uses an **experimental public Core ML backend** because
Core AI's watchOS compiler fails before inference. The shipping Mac/iPhone
Core AI bundle and runtime are unchanged.

### Concurrent Core ML requests

The public async prediction API allows multiple requests to share each loaded
graph. Keeping the refill queue fixed at eight chunks gives these full-recording
three-run medians:

| Maximum in-flight acoustic requests | CTC | TDT |
| ---: | ---: | ---: |
| 1 | 6.034 s · 182× | 10.297 s · 106× |
| 2 | 4.255 s · 257× | 6.928 s · 158× |
| 4 | **4.169 s · 263×** | **4.490 s · 244×** |

All 18 measured passes match the prior sequential Core ML CPU+ANE transcript
exactly, including tokens and chunk boundaries. Four requests improve TDT most,
because CPU decoding can overlap other chunks' accelerator work. This establishes
the benefit of the complete concurrent pipeline, not concurrent execution of
four graphs inside the ANE. At four requests, peak sampled attributed footprint
is about **180 MB CTC / 201 MB TDT**; the shared attributed ANE allocation remains
166.5 MB across the sweep. The first load after rebuilding the app takes 58.4 s;
subsequent loads take about 0.9 s. These are observed loads, not cache-cleared
specialization measurements. No CPU-only tests were repeated for this sweep.

### Sequential CPU control

For the full 18-minute “We choose to go to the Moon” speech (1,095.32 seconds),
three runs after a short-recording warmup give:

| Mode | CPU-only | CPU + ANE | Speedup | CPU WER | CPU + ANE WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| CTC | 16.42 s · 67× | 6.10 s · 180× | 2.69× | 4.50% | 4.55% |
| TDT | 19.44 s · 56× | 10.74 s · 102× | 1.81× | 4.19% | 4.14% |

Both policies use the identical Core ML W8A16 acoustic graphs, sequential
15-second cuts, CPU frontend and, for TDT, the CPU decoder. Timing includes
bounded audio reads, features, predictions, decoding and native word-timing
construction; preparation is separate. All 74 chunks and 17,525,122 samples
are retained. Each policy reproduces its own tokens and boundaries over all
three runs. All runs remain in the foreground at nominal thermal state with
Low Power Mode off. The Core ML and Core AI compressors/backends are qualified
separately; their transcripts are not assumed identical.

The CPU+ANE CTC run spends about 3.85 s in encoder calls, 1.28 s in the frontend,
and 0.45 s in subsampling. TDT adds about 5.29 s of CPU decoding on its median
run, which explains its smaller end-to-end speedup. The 20-second CTC sample
takes 144 ms (139×) through CPU+ANE.

The first Core ML ANE encoder load takes 55.2 s in the isolated control; a
fresh app build prepares both graphs in 58.7 s. Subsequent full-recording
CPU+ANE launches load in about 0.9 s. These are observed loads, not a controlled
cache-invalidation study. The isolated encoder takes 201.7 ms CPU-only versus
54.6 ms CPU+ANE on the same 15-second fixture, excluding loading and validation.
All six calls per policy match the FP32 reference's CTC frame IDs.

Instruments captures matching ANE client evaluations and driver requests for
all three traced encoder calls. The Watch's hardware interval table exposes
compilation/loading but no prediction intervals, so this trace cannot establish
hardware occupancy or exact device-region duration. Neither execution through
ANE nor its speedup establishes arithmetic utilization.

Peak attributed inference footprint is about 182 MB for CPU+ANE CTC and
258 MB for CPU+ANE TDT; CPU-only peaks are 51 MB and 127 MB. These combine
sampled client physical footprint and attributed ANE no-footprint allocations,
not all resident memory: clean file-backed pages and unattributed system memory
are excluded. See the [full-recording receipt](watch-coreml-2026-10-01.json).

Core AI itself reports only CPU on this Watch. ANE-preferred preparation fails
in 89 ms with `AIModelError.failedToSpecialize`. Both the acoustic subsampling
graph under CPU preference and a minimal convolution under default preference
trap inside Apple's `libODIECompiler`, with “sigaction on fatal signals is not
supported.” AoT without an architecture exits successfully but emits no files;
explicitly targeting the public architecture value `m12` aborts with
“Unsupported SoC (m12), could not determine default GPU core count.” Core ML's
successful runs demonstrate that these Core AI failures do not establish a
hardware inability to execute the model. The [diagnostic receipt](watch-2026-10-01.json)
records the controls and failures. This Watch path remains benchmark-only.

## Accuracy and timing validity

The FP32 oracle independently maps the original NeMo weights into Transformers
modules and uses the same exact cuts and greedy decoding. This isolates export
and reduced-precision differences; it does not compare against the source using
its full long-context capacity. Whisper English normalization yields 2,220
reference words in the full speech:

| Mode | FP32 source WER | Core AI WER | Source → Core AI word edits |
| --- | ---: | ---: | ---: |
| TDT | 4.14% (92 errors) | 4.14% (92 errors) | 2 |
| CTC | 4.32% (96 errors) | 4.50% (100 errors) | 7 |

Equal TDT WER does not imply identical source/native transcripts. CTC's net
change is four additional errors, or 0.18 percentage points on this sample.
No broad accuracy claim follows from one recording. Before quantization, the
authored encoder matched the independent source to 0.00060% relative RMS on
the export fixture; the native W8A16 projected encoder differed by 1.75%.

Both modes retain every input sample and return finite, ordered token and word
boundaries within each chunk. Timings derive from the native 80 ms frame grid;
human-annotated boundary accuracy has not been measured. The standalone Swift
CLI reproduced the benchmark's complete tokens and cuts for both short and
long inputs. All 91 model-free Swift tests pass, including the 80/128-bin
frontend comparison and one-layer recurrent predictor test.

## Reproduce

See the [exporter and Swift API](../../Models/Parakeet110M/README.md).

```sh
swift build -c release
.build/release/parakeet-coreai-bench --model /path/to/bundle \
  --audio /path/to/jfk_rice_16k.wav --decoding tdt \
  --runs 3 --output /tmp/tdt.json
.build/release/parakeet-coreai-bench --model /path/to/bundle \
  --audio /path/to/jfk_rice_16k.wav --decoding ctc \
  --runs 3 --output /tmp/ctc.json
python Models/Parakeet110M/validate_recording.py \
  --checkpoint /path/to/extracted-checkpoint --audio /path/to/jfk_rice_16k.wav \
  --tdt /tmp/tdt.json --ctc /tmp/ctc.json \
  --truth /path/to/jfk_rice_16k.txt --output /tmp/source-comparison.json
```

The benchmark's `--decoder auto|cpu|ane|gpu` option controls TDT placement.
Explicit GPU decoding is available as an experiment and is unqualified here.
The selected runtime needs no Python at inference time. Detailed Mac receipts
are in [mac-2026-10-01.json](mac-2026-10-01.json).
