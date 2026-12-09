# Performance and preparation

These are recorded qualification results for specific model bundles, hardware,
and runtime policies. Their source revisions and raw reports live in the linked
benchmarks. A later bundle update may have different performance. Preparation,
cached loading, and inference are measured separately.

## Offline transcription on Mac


M3 MacBook Air, 16 GB, macOS 27 (the machine used for this table is retired;
the results are retained as the historical Mac record). Medians after preparation and warmup; timings
include the frontend, encoder and decoding. File I/O and chunk planning are
excluded except where noted; model preparation is excluded throughout. The audio is JFK's **“We choose to go to the Moon”**
speech: the full recording is **18 minutes 15 seconds**, and the short excerpt
is **20 seconds**. Larger RTFx means faster.

| Bundle / policy | 20s JFK | 18:15 JFK | Long RTFx |
| --- | ---: | ---: | ---: |
| Granite 4.1 NAR, shared shapes + CPU Silero¹ | 0.408 s | 21.90 s | 50.0× |
| Granite 5.0 TurboCTC, multilingual, one shape, quiet chunks ≤60s | 0.128 s | 2.459 s | 445.3× |
| Parakeet V2 fast, fixed 15s chunks | 0.150 s | 1.876 s | 584.0× |
| Parakeet V2 quality, fixed 240s chunks, 45s/240s shapes | 0.153 s | 6.257 s | 175.0× |
| Parakeet V3 fast, fixed 15s chunks | 0.129 s | 1.942 s | 563.9× |
| Parakeet V3 quality, fixed 240s chunks, 45s/240s shapes | 0.189 s | 7.973 s | 137.4× |
| Cohere Transcribe, quiet chunks ≤35s | 0.411 s | 11.949 s | 91.7× |
| Parakeet Ultra, native VAD cuts ≤30s² | 0.192 s | 2.462 s | 444.9× |
| Qwen3-ASR 1.7B, fixed 30s chunks³ | 1.645 s | 38.354 s | 28.6× |
| Parakeet 110M TDT, fixed 15s chunks⁴ | 0.073 s | 0.684 s | 1,602× |
| Parakeet 110M CTC, fixed 15s chunks⁴ | 0.019 s | 0.613 s | 1,787× |

The quality bundles select the smallest available shape that fits each chunk.
These policies use different contexts and decoder placements;
the table compares useful transcription workloads rather than isolating model
architecture. It is one recording on one Mac, not an accuracy ranking.

TurboCTC uses the October 21 multilingual checkpoint, measured on macOS 27.0.1
build 26A434. Its full-file WER is 54/2,220 under Whisper normalization, versus
53/2,220 for the original FP32 checkpoint on the same chunks. See the
[multilingual qualification](../Benchmarks/GraniteTurboCTC/multilingual-2026-10-21.md).

¹ The Granite 4.1 row reuses the earlier paired test at fair thermal state;
its CPU Silero planning is included. The newer rows use normal thermal state.
² Ultra's full-recording VAD adds 0.325 s, for about 2.79 s including planning.
³ Qwen's full row is one final-package verification pass; its prior three-run
median was 39.37 s with identical tokens. Word alignment is excluded.
⁴ Published Fast profile, 144.7 MB, remeasured with bounded file reading and chunk
planning included. TDT uses CPU
decoding for at most two chunks and batched ANE decoding for longer recordings.
The iPhone 15 Pro Max processes the full recording in 0.849 s (TDT) and
0.700 s (CTC), including file reading. See [110M accuracy and placement](../Benchmarks/Parakeet110M/README.md).
A 120-second Quality profile and portable Core ML bonus are also
[published](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-glade).
See [release evidence](../Benchmarks/RELEASES.md) and the individual model benchmarks.
The [runtime comparisons](../Benchmarks/Comparisons/README.md) separate differences
in graph execution from chunking, accuracy and postprocessing tradeoffs.

Device specialization is a separate startup cost. These observed preparation
times include loading and any compilation requested by Core AI, before warmup
or transcription. The compiler's underlying cache state is not fully observable;
these are measurements on this Mac, not guaranteed fresh-install times.

| Bundle | Observed preparation with specialization | Subsequent cached preparation |
| --- | ---: | ---: |
| Granite 4.1 NAR, 59 shared-shape assets (includes cache recovery) | 24 min 2 s | 0.775 s |
| Granite 5.0 TurboCTC, multilingual, one shape | 1 min 36 s | 0.070 s |
| Parakeet V2 fast, one encoder shape | 33 s | 0.060 s |
| Parakeet V2 quality, two encoder shapes | 6 min 2 s | 0.041 s |
| Parakeet V3 fast, one encoder shape | 34 s | 0.10–0.21 s |
| Parakeet V3 quality, two encoder shapes | encoder 5 min 32 s; subsampling 32 s | 0.02–0.05 s |
| Cohere Transcribe, complete published bundle | 3 min 0.5 s | 0.110 s |

V3 quality's component specialization measurements sum to approximately 6 min
4 s, but were recorded in separate processes, not one cold whole-bundle load.
Active caches were preserved. On this recording V3 fast scores 3.56% WER and
quality 3.65% under Whisper normalization; the longer context is not a guaranteed
accuracy improvement. See the release report for independently matched FP32
source results and numerical qualification.

The Granite 4.1 preparation included recovery of missing editor caches;
it is not an isolated clean-install compile. Granite 4.1 measurements preceded
removal of authoring debug metadata, which preserves computation but changes
artifact identity. Granite 5.0, Parakeet and Cohere measurements use the published
source assets. Cohere's complete preparation was remeasured
after invalidating all seven assets through the public Core AI cache API,
followed by a new cached process. These timings exclude warmup and transcription.
See [preparation evidence](../Benchmarks/RELEASES.md) and
[Granite 4.1 startup experiments](../Benchmarks/Granite/RESULTS.md#ahead-of-time-compilation-on-m3).

## Durable preparation history

Glade's Core AI and Core ML model-loading paths automatically record preparation. The
history lives in Application Support under
`Glade/ModelPreparation/<app-bundle-identifier-or-process-name>.jsonl` and remains
across app launches. Hosts can select a different diagnostics directory with
`ModelPreparationLog.setDirectory(_:)`, obtain its path with
`ModelPreparationLog.fileURL`, and read events with `ModelPreparationLog.read()`.

Each attempt records its asset path, Core AI asset hash when available, requested
compute options, available functions, OS, elapsed time and outcome. Calls lasting
at least five seconds write an initial record and periodic elapsed-time records,
so an interrupted compilation leaves evidence. Failures and cancellations are
retained even when fast. Successful Core AI calls under five seconds are omitted
only when the inspected cache artifact predates the call; fresh or unknown cache
evidence is retained. Core ML does not expose equivalent cache evidence, so its
loads are retained. Artifact timestamps are evidence, not proof of a cache hit.

Elapsed time covers the framework preparation call, including cache access and
framework work; it is not a compiler CPU-time measurement. Cache inspection and
append-only, synchronized writes run on a separate serial queue without delaying
model completion. Hosts exporting diagnostics or controlling process shutdown
can `await ModelPreparationLog.flush()` to drain queued writes. A forced process
termination can lose the most recent queued event; previously synchronized
records survive, and the reader tolerates an incomplete final line. No audio,
transcript or device nickname is collected.

## Measured iPhone performance

iPhone 15 Pro Max, iOS 27, Release runtime. Three-run medians on the
same **“We choose to go to the Moon”** clips, after preparation and warmup. Phone
times include bounded WAV reading/conversion, chunking, features, inference and
output delivery; writing reports is excluded. Streaming models process the file
without real-time pauses. These include more host work than the Mac table above.

| Bundle / profile | 20-second clip | 18 min 15 s | Long RTFx |
| --- | ---: | ---: | ---: |
| Cohere Transcribe 2.0 Nano, default batch (16 lanes) | 0.187 s | 4.673 s | 234.4× |
| Cohere Transcribe 2.0, default batch (4 lanes) | 0.500 s | 16.748 s | 65.4× |
| Cohere Transcribe, quiet cuts ≤35s | 0.475 s | 16.034 s | 68.3× |
| Fluid Speech Pro, clean, 30s chunks | — | 3.562 s | 307.5× |
| Parakeet Ultra, native VAD cuts ≤30s | 0.218 s | 3.447 s | 317.7× |
| Granite 5.0 TurboCTC, multilingual | 0.142 s | 3.684 s | 297.3× |
| Granite 4.1 NAR, active shapes + CPU Silero | 0.706 s | 40.877 s | 26.8× |
| Parakeet V2 fast | 0.166 s | 2.418 s | 453.0× |
| Parakeet V2 quality | 0.171 s | 7.189 s | 152.4× |
| Parakeet V3 fast | 0.162 s | 2.498 s | 438.5× |
| Parakeet V3 quality | 0.212 s | 8.767 s | 124.9× |
| Parakeet 110M TDT, 15s | — | 0.849 s | 1,290× |
| Parakeet 110M CTC, 15s | — | 0.700 s | 1,565× |
| Phonon-2 LUT6 | 0.321 s | 3.075 s | 356.2× |
| Bark 3.0 Plus, quiet cuts ≤60s | 0.393 s | 4.845 s | 226.1× |
| Bark 3.0 Pro, quiet cuts ≤60s | 0.381 s | 5.106 s | 214.5× |
| Qwen3-ASR 1.7B, 30s | — | 60.109 s | 18.2× |
| Nemotron English, live 1.12s | 0.356 s | 18.894 s | 58.0× |
| Nemotron 3.5, live 1.12s | 0.386 s | 21.785 s | 50.3× |
| Nemotron 3 Diarization, fast32 | 0.104 s | 5.532 s | 198.0× |
| Nemotron 3 Diarization, fast128 | 0.041 s | 2.129 s | 514.4× |

The multilingual TurboCTC row uses iOS 27.0.1 build 24A446 at fair thermal state;
the other rows use the earlier build 24A437. Its full-file WER is 54/2,220 with
Whisper normalization, with 21 traced ANE predictions and no target GPU intervals.
Cohere rows are iOS 27.2 (24B119) default-batch results from the
[Cohere 2.0 qualification](../Models/CohereV2/README.md); single-lane full
results are 115.5× (Nano) and 49.1× (full). Fluid Speech Pro is iOS 27.2
clean mode; verbatim is 307.3×. Granite 4.1 NAR is the first active-shapes
pass at nominal thermal state (later passes thermally degraded; the
all-shapes policy was terminated on this device). Qwen remained in serious
thermal state after preparation. See the
[110M accuracy and placement](../Benchmarks/Parakeet110M/README.md) and
[Granite measurements](../Benchmarks/Granite/RESULTS.md) for scope details.

Separate complete-recording traces recover all expected encoder/update scopes,
with ANE predictions and zero target-process GPU intervals. Both quality shapes
were checked. Quality decoding uses the CPU; fast Parakeet and the streaming ASR
bundles request ANE decoding. Tiny English joint and diarization embedding calls
have incomplete individual hardware-event coverage, so these traces do not prove
the execution device for every tiny invocation. Placement does not measure ALU
utilization or energy. All timing passes remained foregrounded; nominal/fair
thermals were recorded, and hot post-compilation runs were excluded.

| Bundle / profile | Observed preparation with specialization | Cached preparation |
| --- | ---: | ---: |
| Granite 5.0 TurboCTC, multilingual | 1 min 46 s | 0.092 s |
| Parakeet V2 fast | 47.7 s | 0.115 s |
| Parakeet V2 quality | encoder 446.9 s; subsampling 41.4 s¹ | 0.063 s |
| Parakeet V3 fast | 46.6 s | 0.622 s |
| Parakeet V3 quality | 489.9 s | 0.089 s |
| Nemotron English, live 1.12s | 28.6 s | 0.082 s |
| Nemotron 3.5, live 1.12s | 29.4 s | 0.082 s |
| Nemotron 3 Diarization, fast32 | 24.5 s | 0.135 s |
| Nemotron 3 Diarization, fast128 | 26.2 s | 0.038 s |

¹ Components measured separately: a targeted rebuild of subsampling recovered
ANE placement after an OS compiler-service failure, preserving the encoder cache.
All preparation values reflect observed cache histories,
not guaranteed fresh-install times. See [TurboCTC's multilingual qualification](../Benchmarks/GraniteTurboCTC/multilingual-2026-10-21.md),
[earlier phone qualification](../Benchmarks/Device/release-qualification-2026-09-27.json)
and each linked model card for accuracy checks, preparation scope and limitations.

### iPhone Duo

iPhone Duo (A20 Pro, 12 GB), Release builds, same clips and timing scope as
above. Cohere and Fluid rows are iOS 27.3 (24C5037i); Bark is iOS 27.1
(24A94425), October 24, 2026; Qwen is October 24–25, 2026. All are three-run
warm medians after preparation and warmup.

| Bundle / profile | 20-second clip | 18 min 15 s | Long RTFx |
| --- | ---: | ---: | ---: |
| Cohere Transcribe 2.0 Nano, default batch (16 lanes) | 0.113 s | 2.219 s | 493.7× |
| Cohere Transcribe 2.0, default batch (4 lanes) | 0.234 s | 7.554 s | 145.0× |
| Fluid Speech Pro, verbatim, 30s chunks | — | 2.274 s | 481.7× |
| Fluid Speech Pro, clean, 30s chunks | — | 2.324 s | 471.4× |
| Bark 3.0 Plus, quiet cuts ≤60s | — | 2.347 s | 466.8× |
| Bark 3.0 Pro, quiet cuts ≤60s | — | 2.581 s | 424.4× |
| Qwen3-ASR 1.7B, 30s | — | 27.655 s | 39.6× |
| Cohere Transcribe, quiet cuts ≤35s | 0.231 s | 7.711 s | 142.0× |
| Parakeet Ultra, native VAD cuts ≤30s | 0.165 s | 2.025 s | 540.8× |
| Parakeet V2 fast, 15s | 0.135 s | 1.494 s | 733.3× |
| Parakeet V3 fast, 15s | 0.124 s | 1.501 s | 729.8× |
| Granite 5.0 TurboCTC, multilingual | 0.073 s | 1.471 s | 744.6× |
| Parakeet 110M TDT, 15s | 0.051 s | 0.674 s | 1,624.8× |
| Parakeet 110M CTC, 15s | 0.021 s | 0.507 s | 2,162.5× |
| Phonon-2 LUT6 | 0.258 s | 1.734 s | 631.8× |
| Granite 4.1 NAR, two-pass + CPU Silero | 0.816 s | 12.678 s | 86.4× |
| Parakeet V2 quality, 240s | 0.108 s | 3.885 s | 281.9× |
| Parakeet V3 quality, 240s | 0.141 s | 5.267 s | 208.0× |

Cohere single-lane full results are 195.3× (Nano) and 84.4× (full); see the
[Cohere 2.0 qualification](../Models/CohereV2/README.md). Fluid passes ran at
nominal (verbatim) and fair (clean) thermal state through the recording API,
which includes WAV conversion and chunk planning. Bark phone timing likewise
includes WAV reading/conversion and planning; its Mac timings exclude them.
Qwen phone timing includes bounded reading, chunking, features, inference,
and output delivery. The additional rows above were measured December 8,
2026, on iOS 27.3 (24C65) with the same harness and scope; raw reports are
filed beside the per-model benchmarks (`device-duo-*-2026-12-08.json`).
Granite 4.1 NAR on the Duo uses the two-pass protocol above (single
pass, thermal 0 throughout, peak client footprint 4.16 GB): direct mode
was jetsam-killed at load with ~4.3 GB of resident shape handles, after
a 1062-second first specialization of all 59 assets.

## Upstream Open ASR Leaderboard reference

Many Glade bundles convert upstream checkpoints that have been scored on
Hugging Face's [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)
(English short-form tab, snapshot v1.18.1, December 7–8, 2026). The table
below is a quick accuracy reference for those upstream models. **These are
not measurements of Glade bundles**: the leaderboard runs reference
implementations (mostly GPU/floating-point), while Glade ships quantized
Core AI/Core ML conversions of the same checkpoints. Glade generally
follows upstream chunking and precision where upstream defines them,
with its own choices only where upstream leaves them open, so Glade's
WER can differ from these scores in either direction. English
short-form sets only; multilingual and long-form results live on separate
leaderboard tabs. `Avg (7)` averages the seven public sets in the results
CSV; `Avg (9)` adds the leaderboard's two private aggregates (scripted and
conversational) where published.

| Glade bundle | Upstream leaderboard entry | Avg (7) WER % | Avg (9) WER % |
| --- | --- | ---: | ---: |
| Cohere Transcribe 2.0 | `CohereLabs/cohere-transcribe-2.0` | 4.39 | 4.97 |
| Cohere Transcribe 2.0 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | 5.22 | 5.77 |
| Fluid Speech Pro | `FluidVoice-Labs/fluid-speech-pro` | 5.43 | 6.06 |
| Qwen3-ASR 1.7B | `Qwen/Qwen3-ASR-1.7B-hf` | 5.75 | 6.15 |
| Parakeet Ultra | `moondream/parakeet-ultra` | 6.05 | 6.56 |
| Cohere Transcribe | `CohereLabs/cohere-transcribe-03-2026` | 6.26 | 6.72 |
| Parakeet TDT V2 | `nvidia/parakeet-tdt-0.6b-v2` | 6.43 | 6.93 |
| Granite Speech 4.1 2B NAR | `ibm-granite/granite-speech-4.1-2b-nar` | 6.45 | 7.16 |
| Parakeet TDT V3 | `nvidia/parakeet-tdt-0.6b-v3` | 6.51 | 7.04 |
| Parakeet TDT–CTC 110M | `nvidia/parakeet-tdt_ctc-110m` | 6.61† | — |
| Granite 5.0 TurboCTC | `ibm-granite/granite-speech-5.0-470m-turboctc` | 6.84 | 7.41 |
| Nemotron English streaming | `nvidia/nemotron-speech-streaming-en-0.6b` | 6.89 | 7.47 |
| Phonon-2 | `FermionResearch/Phonon-2` | 7.23 | — |
| Nemotron 3.5 streaming | `nvidia/nemotron-3.5-asr-streaming-0.6b` | 10.51 | 11.09 |

† Last seen in the July 2026 results CSV; not present on the current board.

No leaderboard coverage was found for Bark 3.0 Plus/Pro.
Silero VAD, Nemotron diarization, and the Qwen forced aligner are not
ASR-WER entries. Streaming entries are final-transcript WER at each
model's configured lookahead, fed as fast as compute allows — the English
short-form tab does not pace audio or measure latency (the Nemotron
English entry follows NVIDIA's 1.12-second configuration, matching
Glade's 1.12-second update tier). The leaderboard also lists the same Parakeet V2/V3
weights under a `fast-gpu-asr` integration with lower WER (5.44/5.46 Avg
(7)); Glade's runtimes are separate implementations, so the base rows
above are the closer reference. Leaderboard RTFx figures are measured on
datacenter GPUs and are not comparable to the phone tables above.

## Streaming transcription on Mac

The [Nemotron benchmark](../Benchmarks/Nemotron/README.md) records source
accuracy, decoder placement, and the measured update cadence.

| Streaming bundle (1.12s updates) | 20s JFK | 18:15 JFK | Long RTFx |
| --- | ---: | ---: | ---: |
| [Nemotron English](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-glade), ANE decoder | 0.265 s | 14.676 s | 74.6× |
| [Nemotron 3.5 Multilingual](https://huggingface.co/coder543/nemotron-3.5-asr-streaming-0.6b-glade), ANE decoder | 0.300 s | 17.097 s | 64.1× |

These are three-run medians on the same M3, processing preloaded PCM without
realtime waits; features, decoding, partial text and final flush are included.
Packaged preparation took 25.72 / 26.54 seconds, then 0.054 / 0.061 seconds in
cached processes. Related driver caches may have been reused. Bounded traces
cover encoder and decoder: 414 / 435 ANE predictions, zero observed GPU
intervals. Phone qualification is reported in the linked benchmark; energy use
remains unmeasured. See the linked
benchmark for source accuracy, the multilingual context difference versus
FluidAudio, and the distinction between placement and occupancy.

## Diarization, alignment, and synthesis

| Task | Measurement evidence |
| --- | --- |
| Nemotron 3 Diarization | [Mac comparison and source accuracy](../Benchmarks/NemotronDiarization/README.md) |
| Native and forced word timings | [Alignment qualification](../Benchmarks/Alignment/README.md) |
| Qwen3 ForcedAligner | [Export, numerical controls, runtime and preparation](../Models/QwenForcedAligner/README.md) |
| Kokoro synthesis | [Runtime controls](../Benchmarks/Kokoro/README.md) and [native 510-phoneme context](../Benchmarks/Kokoro/NativeContext.md) |
| Paradee synthesis | [Mac speed, placement, memory and intelligibility](../Benchmarks/Paradee/README.md) |
| Pocket synthesis | [Mac speed, original-author comparison, placement and intelligibility](../Benchmarks/Pocket/README.md) |
| MOSS synthesis | [Generation/codec controls](../Benchmarks/MOSS/README.md) and [mapped weights, memory and phase switching](../Benchmarks/MOSS/NativeMemory.md) |
| Shared synthesis interfaces | [All four backends, incremental recovery and MFA word timings](../Benchmarks/TTS/SharedInterfaces.md) |
| Apple Watch Core ML profiles | [Preparation, inference, and scheduling comparisons](../Benchmarks/WatchCoreML/README.md) |

For comparisons with other runtimes, start with
[the comparative analysis](../Benchmarks/Comparisons/README.md). It distinguishes
execution speed from differences in chunking, decoder work, accuracy and
postprocessing. ANE activity in a trace establishes execution, not ALU occupancy
or energy consumption.
