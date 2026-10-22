# Granite Speech 5.0 470M TurboCTC

These historical measurements use the previous English-only checkpoint. See the
[multilingual checkpoint qualification](multilingual-2026-10-21.md) for current results.

Measured on the 16-GB M3 MacBook Air, macOS 27 build 26A428, September 26, 2026.
This is a specialized CTC implementation, not the Granite 4.1 editor runtime.
All shipping inference uses public Core AI APIs.

## Fourier attention and concurrent submission

The optimized six-shape model processes full JFK in **2.267 seconds median**
(**483.09x real time**), versus a fresh **3.625-second** control with the existing
gather implementation. This is **37.4% less elapsed time**, or a **1.60x speedup**.
The existing 21 contiguous chunks and every input sample are preserved.

| Configuration | Median full JFK seconds |
| --- | ---: |
| Existing gather graph, one call at a time | 3.624568 |
| Existing gather graph, two concurrent calls | 3.309445 |
| Fourier graph, window batch 4, two concurrent calls | **2.267337** |
| Same final Fourier graph, four concurrent calls | 2.267412 |

The selected result is five warm runs: 2.256534, 2.275409, 2.272999, 2.267337,
and 2.246466 seconds. Controls use three runs. These include the CPU frontend,
model execution and CTC decoding; file reading, chunk planning, preparation and
warmup are excluded. Concurrent stage sums overlap and are not additive wall
time. The 20-second clip takes **40.114 ms median**, versus the earlier 56.742 ms.
The previous matched transcribe.cpp result remains 10.068 seconds; it was not
rerun for this experiment.

The relative-position rewrite represents the complete learned 255-offset table
with 256 real Fourier coordinates. It replaces indexed gather with projections
and rotations, retaining every offset and frequency. It changes floating-point
order and keeps the new projection constants in FP16. A matched gather control
with FP16 relative weights took 27.702 ms for four real blocks, versus 27.756 ms
with the original quantized relative table and 16.777 ms for Fourier. Changing
relative-weight precision therefore does not explain the measured speedup.

Window batches 1/2/4/8 measured 17.137/16.725/16.777/16.664 ms in that probe.
Full-recording tests reversed the slight isolated advantage of batch 8: its
two-shape bundle took 2.295 seconds versus 2.269 seconds for batch 4. The final
export keeps batch 4 and all six original shared-weight capacities. Two-call
concurrency matches four-call throughput with fewer active predictions, so two
is the new default. Whole-recording input remains bounded to eight chunks by
default, and callbacks stay ordered.

Every full-recording run, all twelve additional clips, the 20-second clip, and
30-/40-second native shape controls retain **identical token sequences to the
existing Core AI implementation**. The existing JFK precision tradeoff remains:
61/2,220 Whisper-normalized word errors versus 56/2,220 for the FP32 source.
All six capacities pass FP32 frame-ID parity before conversion. The release
build and all 35 model-free tests pass. These samples are limited quality checks.

A separate Instruments run with serial submission observed ANE predictions for
all 21 graph calls and zero target GPU intervals. All six functions carry
fully-ANE compiler placement flags. These establish placement, not ALU occupancy.
Traced timings are excluded from the performance table.

The attributed runtime package is **516,257,187 bytes**; its single source asset
is about 515.1 MB and its public Core AI cache about 517.0 MB. First preparation
took **326.9 seconds**, versus 230.5 seconds for the fresh gather control. This
is a source asset requiring device specialization, with a longer cold startup
in exchange for faster warm execution. Process footprint does not include all
memory owned by ANE drivers or services.

[`fourier-optimization-2026-09-26.json`](fourier-optimization-2026-09-26.json)
records individual measurements, numerical checks, source hashes, cache details
and the reproduction command. Earlier measurements below describe the original
gather implementation.

The optimized package is archived with verified SHA256 checksums at
`/Volumes/aiscratch/lexeme-granite-coreai/granite5-turboctc/fourier-release-2026-09-26`.
The local package is `/tmp/granite5-fourier-release`. About 4.46 GB of temporary
probe models, losing variants, checkpoint copies and their public caches were
removed after preserving the reports. Both the original control and optimized
six-shape model remain available locally.

## Warm, matched-chunk comparison

The complete JFK WAV contains 17,525,122 samples (1,095.320125 seconds). The
recording chunker preserves all samples in 21 contiguous chunks, each at most
60 seconds. Both runtimes receive identical chunk boundaries and PCM. No VAD,
overlap deduplication, discarded silence, or shortened attention is used here.

| Mac implementation | Full JFK median | RTFx |
| --- | ---: | ---: |
| Lexeme packaged transcribe.cpp, Q8_0, Metal, 4 CPU threads | 10.068 s | 108.79 |
| Core AI W8A16, four fused stages, four shared capacities | 4.095 s | 267.50 |
| Core AI W8A16, one fused graph, two capacities | 4.098 s | 267.30 |
| Same fused graph, batched CPU mel projection | 3.831 s | 285.87 |
| Same computation, six shared capacities | **3.647 s** | **300.36** |

Three measured full passes follow one complete warmup. These timers include the
CPU frontend, model execution and greedy CTC/token decoding; file reading,
chunk planning, model preparation and unloading are excluded. The final three
passes started and ended at nominal thermal state. Fusion, frontend batching,
and the extra shapes preserved every transcript token and chunk boundary.
These are limited recordings, not a general throughput or accuracy guarantee.
The native baseline was repeated after the optimization experiments; its earlier
median was 10.082 s. No meaningful baseline drift was observed.

For the 20-second JFK excerpt, the final Core AI median is **56.74 ms (352.47×)**
over five warmed repetitions, versus **179.98 ms (111.12×)** for transcribe.cpp.
The transcripts match. The whole-file CLI separately completed full JFK in
**3.79 s wall time** with cached preparation, including bounded file reading,
chunk planning, model loading, output serialization and cleanup. That is one
process measurement rather than the warm inference median. Its first fresh
process took 232.44 s including compilation. Both CLI passes matched every
sample boundary and token from the warm benchmark.

## Accuracy and numerical validation

- Every exported capacity passes FP32 authoring parity against Transformers
  5.16.0 before conversion. Final frame IDs match exactly; separate intermediate
  stages have relative RMS error below 1e-4.
- Swift frontend parity on the 20-second clip is below 1e-6 relative RMS against
  the reference frontend. A model-free test also checks batched/framewise mel
  projection parity, including the final partial batch.
- On full JFK, the pinned FP32 source and transcribe.cpp have 123 / 2,219 primary
  benchmark word errors (5.543%); Core AI has 128 / 2,219 (5.768%). With Whisper
  English normalization, which also reconciles number formatting, the scores
  are 56 / 2,220 (2.523%) and 61 / 2,220 (2.748%) respectively. The five additional
  errors are a measured precision tradeoff, not exact source parity.
- Full FP16 Core AI has 127 primary errors, so the entire difference cannot be
  attributed to INT8 weights. It took 6.081 s with the original frontend.
- On twelve intact LibriSpeech clips (108.735 s, 253 normalized words), FP32,
  transcribe.cpp, and Core AI produce **identical transcripts**, with two word
  errors each (0.791%). This is a small independent smoke evaluation.
- Every repeated warm pass was checked for stable tokens/text.

## Placement, packaging and startup

A separate full-file Instruments run observed **21 graph calls, 21 ANE
predictions, and zero target-process GPU intervals**. ANE prediction intervals
totaled 3.340 s within 3.420 s of graph scopes; traced transcription took 3.701 s.
Compiler manifests mark all six functions fully placed on ANE. These establish
execution placement, not arithmetic occupancy, memory bandwidth, or energy.

The final graph uses channels-first tensors, explicit per-head window attention,
the checkpoint's two stride-2 blocks, and its middle CTC self-conditioning.
It fuses all sixteen blocks and both uses of the tied vocabulary projection.
Only eight partition winners per output frame return to the CPU. Splitting the
vocabulary keeps local token indices exactly representable in FP16.

The source asset is **513,138,700 bytes**; the complete attributed package is
about 514.3 MB. Capacities 512, 1024, 1536, 2048, 2560, and 3072 correspond to
10.24-second steps and share one set of weights. Its public Core AI cache is
about 514.5 MB, not six independent copies. First preparation of all six shapes
took **230.07 s** in the benchmark process. This is a source `.aimodel`, not an
ahead-of-time compiled artifact; other processes/devices/OS builds may compile
again. Process footprint alone excludes external ANE driver/service allocations.

## Rejected experiments

- Quantizing the small convolution output projections caused large intermediate
  numerical errors. The selected W8A16 export retains those weights in FP16.
- Retaining the CTC projections in FP16 produced the same JFK word error count
  as the selected W8A16 model and slowed the original pipeline to 4.369 s.
- Folding attention heads into the batch dimension with one QKV projection
  passed FP32 authoring parity but triggered ANE compiler failures on M3. Its
  run was stopped during warmup; it is not an ANE speed result.
- Whole-model fusion alone did not improve warm latency over the four-stage
  graph. It did remove a duplicated tied projection and simplify packaging.

## Provenance

- Source: `ibm-granite/granite-speech-5.0-470m-turboctc`, revision
  `286456107c8ba1161f5c22dfe85466402c88333b`, Apache-2.0.
- Native implementation: Lexeme's packaged CTranscribe framework from
  transcribe.cpp `c83df3f229accd6f769cb91b638cd365f3624c9c`.
- GGUF: `handy-computer/granite-speech-5.0-470m-turboctc-gguf`, revision
  `2b0b44d0d6c8b94a2e4f04a2cf3ec6a5c054463b`, Q8_0 SHA256
  `0408fe0b33be19af5be423d8ba6b43768608b6f065e1ac97b78c84b55c140738`.
- Full JFK SHA256:
  `4c75c2e9e8beaf7140f5d6dc496f36def3d1084a10f7b363482d0bcbc675ce2b`.
- Text: `coder543/stt-bench-matrix`, revision
  `4689df1aec5dd0e96b223caf3a9a176675c10fa5`, `samples/jfk_rice_16k.txt`.
- Additional clips: `hf-internal-testing/librispeech_asr_dummy`, revision
  `5be91486e11a2d616f4ec5db8d3fd248585ac07a`. The pre-existing evaluation manifest
  pins each intact recording and its SHA256.
- Conversion: coreai-torch 0.4.2, Torch 2.9.0. Pin Transformers 5.16.0 separately
  from older Granite 4.1 reference environments.

Model bytes, raw transcripts/tensors and Instruments traces remain outside Git.
The benchmark scripts record the exact plan, per-run times, thermal state,
precision, revision and outputs; `compare.py` scores saved results without
running inference.

The checkpoint, attributed release, four-stage control and raw Mac reports are
archived with verified SHA256 hashes under
`/Volumes/aiscratch/lexeme-granite-coreai/granite5-turboctc`. Superseded local
exports and their exact source-hash caches were removed. The selected source
bundle and caches remain available locally; user audio was preserved.

## Integration validation

The library's 31 model-free tests and Lexeme's 63 targeted unit tests pass.
The one targeted iPhone Simulator UI test selects the distinct Core AI model,
runs/stops fake benchmarks, and checks that audio/model selection survives UI
updates. Release builds of Lexeme and the physical-device harness pass.

The model is installed in Lexeme's shared model storage on Mac and iPhone.
The existing transcribe.cpp model remains a separate benchmark choice. TurboCTC
currently uses local-folder import; no converted TurboCTC Hugging Face repository
has been published by this work. Its public-API runtime is available only on
physical devices; Simulator keeps the rest of the app functional.

The phone harness is installed with the Core AI and Q8_0 inputs and the complete
JFK file. It preserves screen wakefulness, logs lifecycle/thermal state, and can
compare both runtimes under the same file reader/chunker. The phone was locked
at deployment; **there is no new iPhone inference result yet**. An unlocked,
foreground run remains necessary before making any device performance claim.
