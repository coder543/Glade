![Glade — a sunlit woodland clearing stirred by a gentle breeze](Documentation/Assets/glade-banner.png)

# Glade

Speech and audio for Swift apps on Apple silicon. Glade provides transcription,
experimental synthesis, word alignment, voice activity detection, and speaker
diarization through specialized Core AI and Core ML runtimes. It targets
macOS 27 and iOS 27, with Core ML speech support on watchOS 27.

Recognizers include **Granite Speech 4.1 2B NAR**,
**Granite Speech 5.0 470M TurboCTC**, **Parakeet TDT V2/V3**, and
**Cohere Transcribe**, **Parakeet Ultra**, and **Qwen3-ASR 1.7B**, each with its
own specialized graph/runtime.
The smaller [Parakeet TDT–CTC 110M](Models/Parakeet110M/README.md) offers both
decoding modes from one shared encoder, selected with the Swift API or the
CLI's `--decoding tdt|ctc`. Both modes provide native word timings.
Speech recognizers prefer the Neural Engine. Explicit GPU scheduling is experimental
and opt-in; preference does not guarantee every operator's placement.
The shipping library and CLI use public Apple APIs only.

[Kokoro-82M](Models/Kokoro/README.md) adds an unpublished phonemes-to-PCM synthesis
prototype: the tuned M3 experiment generates 4.575 seconds of audio in about
142 ms (32.3×), versus 323 ms through MLX-Audio. Its text, prosody and acoustic
stages prefer ANE, with CPU recurrent
prediction and an explicitly GPU waveform generator. The current Mac work
qualifies numerical outputs and measures input-profile padding separately;
it does not establish an all-ANE generator or iPhone support.

[Paradee-8M](Models/Paradee/README.md) adds a specialized single-voice English
synthesis experiment. Its 12.3 MB mixed-precision bundle generates the full Moon
speech reference in 8.43 seconds (95.6×), versus 47.37 seconds through the unchanged
FluidAudio default on this M3. Text, prosody and acoustic decoding execute on ANE,
with a GPU generator and native CPU recurrence/FFT/phase correction. Both outputs
pass the complete-text Cohere check. This is Mac qualification; bundles remain
unpublished. See [the measurements](Benchmarks/Paradee/README.md).

Apps can share on-device specializations by setting the Info.plist string
`GladeModelCacheAppGroup` to an entitled App Group identifier and using the
same model files. All library loaders, retry invalidation and `STTModelCache`
cleanup use that group cache. A declared but unavailable group reports an error
instead of silently compiling into a private cache. Without the key, command-line
tools and other clients retain Core AI's default app-local cache. Existing private
cache entries are not migrated; Core AI may specialize again on the first shared
load. Default OS purge policies still apply, including invalidation on OS updates.

The App Group cache is experimental. On September 28, iPhone tests of identical
Cohere source graphs failed to specialize with a shared cache but succeeded
with `.default`. Lexeme and VoiceTyper therefore use app-private specialization
caches while continuing to share downloaded weights. See the
[controlled cache comparison](Benchmarks/Device/shared-cache-2026-09-28.md).

Qwen3 ForcedAligner supplies optional word alignment, and Silero supplies public
CPU voice activity detection without another speech-runtime dependency.

Parakeet Ultra retains Moondream's native speech head to choose pauses within
30-second chunks and returns TDT word timings. Qwen3-ASR uses 30-second chunks,
up to eight independent decoder lanes and compact 512/1,024-position caches.
Its audio encoder and autoregressive text stages prefer the ANE. Both bundles
carry their runtime configuration and have a single published variant; the
four-minute Qwen experiments remain separate from the distribution.

[Phonon-2](Models/Phonon/README.md) is an experimental Parakeet-derived TDT
implementation with lossless palette storage and the publisher's pause policy.
The current Mac candidate transcribes the full Moon speech in 2.46 seconds
versus 12.67 seconds through the publisher's MLX runtime, with comparable
reference accuracy. On iPhone 15 Pro Max, the compact and faster bundles take
5.35 and 3.08 seconds end to end, respectively, with matching transcripts and
verified ANE execution. A separate size-focused design preserves the original
packed encoder weights and supplies them as ANE tensor inputs: 217.2 MB raw,
a 178.6 MB lossless archive, and 5.33 seconds for the full speech on
M3 with the same transcript. It uses more working memory (about 2.2 GB) and has
Mac qualification only. Bundle size and first-use preparation are measured
separately. All three designs are available in the
[experimental Phonon-2 repository](https://huggingface.co/coder543/phonon-2-coreai-experimental),
including lossless download archives. LUT6 is recommended for speed.

**Nemotron English and Nemotron 3.5 Multilingual** support persistent
1.12-second live updates. Their specialized bundles can place both the encoder
and recurrent predictor/vocabulary head on the ANE; a CPU decoder remains a
comparison path. These streaming workloads are measured separately from the
offline recognizers below. See [accuracy, placement and cadence results](Benchmarks/Nemotron/README.md).
The CLI recognizes the bundle; the Swift API is `NemotronStreamingTranscriber`.

For interactive clients, `NemotronLiveTranscriber` enables 160 ms speculative
word previews when the installed English bundle supports them, corrected by
the independent 1.12 s quality stream. Pass `lowLatencyPreview: false` to load
and run only the quality stream. Single-mode bundles work with either setting.
Speculative sentence punctuation waits for quality confirmation to avoid
blinking at each correction. Final text always comes from quality; use
`policy: .catchUp` when replaying buffered audio to skip speculative work.

| Streaming bundle (1.12s updates) | 20s JFK | 18:15 JFK | Long RTFx |
| --- | ---: | ---: | ---: |
| [Nemotron English](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-coreai), ANE decoder | 0.265 s | 14.676 s | 74.6× |
| [Nemotron 3.5 Multilingual](https://huggingface.co/coder543/nemotron-3.5-asr-streaming-0.6b-coreai), ANE decoder | 0.300 s | 17.097 s | 64.1× |

These are three-run medians on the same M3, processing preloaded PCM without
realtime waits; features, decoding, partial text and final flush are included.
Packaged preparation took 25.72 / 26.54 seconds, then 0.054 / 0.061 seconds in
cached processes. Related driver caches may have been reused. Bounded traces
cover encoder and decoder: 414 / 435 ANE predictions, zero observed GPU
intervals. Phone qualification is reported in the linked benchmark; energy use
remains unmeasured. See the linked
benchmark for source accuracy, the multilingual context difference versus
FluidAudio, and the distinction between placement and occupancy.

**Nemotron 3 Diarization** has a separate `NemotronDiarizer` API and JSON CLI
output, preserving streaming speaker-cache state and overlapping speakers.
FP16 fast32/live and fast128/final process the full Moon speech in **5.44 s**
and **2.10 s**, versus **7.43 s** and **3.55 s** through FluidAudio on this M3.
These are warmed, unpaced processing measurements, not live update delays or
energy measurements. See [the comparison and source-accuracy checks](Benchmarks/NemotronDiarization/README.md).

## Measured bundle performance

M3 MacBook Air, 16 GB, macOS 27. Medians after preparation and warmup; timings
include the frontend, encoder and decoding. File I/O and chunk planning are
excluded except where noted; model preparation is excluded throughout. The audio is JFK's **“We choose to go to the Moon”**
speech: the full recording is **18 minutes 15 seconds**, and the short excerpt
is **20 seconds**. Larger RTFx means faster.

| Bundle / policy | 20s JFK | 18:15 JFK | Long RTFx |
| --- | ---: | ---: | ---: |
| Granite 4.1 NAR, shared shapes + CPU Silero¹ | 0.408 s | 21.90 s | 50.0× |
| Granite 5.0 TurboCTC, one shape, quiet chunks ≤60s | 0.123 s | 2.433 s | 450.3× |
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
¹ The Granite 4.1 row reuses the earlier paired test at fair thermal state;
its CPU Silero planning is included. The newer rows use normal thermal state.
² Ultra's full-recording VAD adds 0.325 s, for about 2.79 s including planning.
³ Qwen's full row is one final-package verification pass; its prior three-run
median was 39.37 s with identical tokens. Word alignment is excluded.
⁴ Published Fast profile, 144.7 MB, remeasured with bounded file reading and chunk
planning included. TDT uses CPU
decoding for at most two chunks and batched ANE decoding for longer recordings.
The iPhone 15 Pro Max processes the full recording in 0.849 s (TDT) and
0.700 s (CTC), including file reading. See [110M accuracy and placement](Benchmarks/Parakeet110M/README.md).
A 120-second Quality profile and portable Core ML bonus are also
[published](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-coreai).
See [release evidence](Benchmarks/RELEASES.md) and the individual model benchmarks.
The [runtime comparisons](Benchmarks/Comparisons/README.md) separate differences
in graph execution from chunking, accuracy and postprocessing tradeoffs.

Device specialization is a separate startup cost. These observed preparation
times include loading and any compilation requested by Core AI, before warmup
or transcription. The compiler's underlying cache state is not fully observable;
these are measurements on this Mac, not guaranteed fresh-install times.

| Bundle | Observed preparation with specialization | Subsequent cached preparation |
| --- | ---: | ---: |
| Granite 4.1 NAR, 59 shared-shape assets (includes cache recovery) | 24 min 2 s | 0.775 s |
| Granite 5.0 TurboCTC, one shape | 1 min 30 s | 0.037 s |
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
See [preparation evidence](Benchmarks/RELEASES.md) and
[Granite 4.1 startup experiments](Benchmarks/Granite/RESULTS.md#ahead-of-time-compilation-on-m3).

## Measured iPhone performance

iPhone 15 Pro Max, iOS 27 build 24A437, Release runtime. Three-run medians on the
same **“We choose to go to the Moon”** clips, after preparation and warmup. Phone
times include bounded WAV reading/conversion, chunking, features, inference and
output delivery; writing reports is excluded. Streaming models process the file
without real-time pauses. These include more host work than the Mac table above.

| Bundle / profile | 20-second clip | 18 min 15 s | Long RTFx |
| --- | ---: | ---: | ---: |
| Granite 5.0 TurboCTC | 0.145 s | 3.029 s | 361.6× |
| Parakeet V2 fast | 0.166 s | 2.418 s | 453.0× |
| Parakeet V2 quality | 0.171 s | 7.189 s | 152.4× |
| Parakeet V3 fast | 0.162 s | 2.498 s | 438.5× |
| Parakeet V3 quality | 0.212 s | 8.767 s | 124.9× |
| Nemotron English, live 1.12s | 0.356 s | 18.894 s | 58.0× |
| Nemotron 3.5, live 1.12s | 0.386 s | 21.785 s | 50.3× |
| Nemotron 3 Diarization, fast32 | 0.104 s | 5.532 s | 198.0× |
| Nemotron 3 Diarization, fast128 | 0.041 s | 2.129 s | 514.4× |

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
| Granite 5.0 TurboCTC | 5.7 s² | 0.051 s |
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
² Granite reused underlying caches from related graph tests; this is not a cold
compilation measurement. All preparation values reflect observed cache histories,
not guaranteed fresh-install times. See [phone qualification](Benchmarks/Device/release-qualification-2026-09-27.json)
and each linked model card for accuracy checks, preparation scope and limitations.

## Build and transcribe

Requires Xcode 27. Model weights are separate from this repository. The library
also builds for iOS Simulator without Core AI: audio helpers and protocols remain
available, while `makeTranscriber` throws `GraniteError.unsupportedPlatform`.
Inference requires a physical Apple device.

```sh
swift build -c release --product glade
swift run -c release glade --model /path/to/granite-bundle recording.m4a
swift run -c release glade --model /path/to/granite-bundle \
  --vad /path/to/silero-bundle --output transcript.txt recording.wav
```

The CLI decodes formats supported by AVFoundation, downmixes to mono, and uses
a persistent converter to resample to 16 kHz. Audio buffering is bounded; input
duration does not require proportionally more model memory. Plain text is emitted
one chunk per line. `--json` emits JSON Lines with text, draft, token IDs, start
sample and sample count at 16 kHz. Output files must not already exist. Preparation and diagnostics
are not mixed into transcript output.

`--chunk-seconds 30` selects a lower chunk cap; defaults come from the model.
Granite uses at most 60 seconds and Cohere at most 35. Published Parakeet
`fast` and `quality` bundles use fixed 15-second and 240-second chunks,
respectively, with bounded decoder batches and four encoder requests in flight.
The chunking policy is part of the measured speed/quality tradeoff. VAD does
not move the fixed Parakeet boundaries.
Fixed exports with smaller editor capacity use a conservative lower cap.
Fused-only bundles check the actual audio-plus-draft token count. If a chunk
exceeds the editor graph's capacity, the recording runner splits that chunk
near a pause and retries, reusing the original VAD probabilities. It preserves
all samples and absolute offsets; it never truncates the draft or attention.
The runtime never intentionally drops silence, noise, or a short final tail.
Silero runs on CPU and chooses likely non-speech boundaries in the final quarter of a chunk.
Without Silero, or if no sufficiently confident pause exists, the chunker chooses
a low-energy boundary. This is final transcription, not a live streaming model.

`--compute hybrid` runs some independent encoder tiles on the GPU concurrently
with ANE tiles. With a tiled-editor bundle, `--compute hybrid-attention` also
overlaps separate attention key tiles, preserving all keys and merge order.
Fused-only bundles keep the complete editor on its ANE-preferred path in both
hybrid modes. These modes load additional GPU
specializations from the same weights.
This can increase compilation time, memory and energy use. Benchmark results,
accuracy differences and limitations are in [RESULTS](Benchmarks/Granite/RESULTS.md).
Whole-chunk encoder bundles currently support ANE scheduling only; they reject
the experimental hybrid policies instead of loading unused GPU specializations.

On the M3, the optimized W8A16 bundle transcribes the complete 18:15 JFK recording
in **21.53 seconds median**, or **21.92 seconds with CPU Silero**. Shared static
editor shapes, wider projector linear operations, and a whole-chunk encoder
reduce the matched fixed-shape baseline from 32.94 seconds. All emitted tokens,
chunk boundaries and 17,525,122 samples match that baseline. WER remains
52 / 2,219 words (2.343%); this is one recording, not a general accuracy claim.
The full trace contains 1,844 ANE predictions and zero target GPU intervals.

The 59-asset bundle shares weights across editor shapes. It preserves the small
Conformer convolution output projections in FP16 to avoid an observed compiler
sensitivity. All timings exclude preparation and warmup. See
[the measurements and remaining limits](Benchmarks/Granite/RESULTS.md#shared-shapes-and-whole-chunk-encoder).

A follow-up adds four shared encoder capacities for 10.1 MB of extra source
assets. In paired tests with CPU Silero, this reduces full-file latency from
22.96 to 21.90 seconds and the 20-second clip from 0.818 to 0.408 seconds, with
identical transcript tokens and chunk boundaries. Both policies ran at the same
fair thermal state. See the [comparison and startup costs](Benchmarks/Granite/RESULTS.md#full-model-shared-encoder-shapes).

The default recording API uses two passes for whole-chunk fused ANE bundles:
CPU Silero plans boundaries, the acoustic stage encodes all chunks, then the
editor processes those chunks after the acoustic stage is released. The lossless
FP16 handoff stays in RAM by default, including iOS (about 44.8 MB for JFK).
`STTHandoffStorage.disk` is an explicit option; neither mode changes model
computation or discards audio. Capacity retries preserve all input samples.
Progress covers both passes; transcript callbacks begin during editing.

Staged execution retains all supported shapes within the active stage by default
on both platforms. Direct/interleaved iOS execution still defaults to retaining
only the selected shape; explicit residency overrides remain available.

The disk-backed two-pass experiment reduces peak Mac neural attribution from
**4.688 to 2.627 GB**, and client footprint from **2.121 to 1.238 GB**. Upfront
Silero plus transcription work takes 21.21 seconds; cached loading brings the
session to 25.06 seconds. On iPhone 15 Pro Max, the same experimental schedule
completes with **4.06 GB** sampled app footprint, compared with 5.77 GB for the
previous interleaved path. All drafts, tokens and boundaries match. The phone's
30.03-second session includes a brief inactive startup and is not a controlled
uninterrupted timing. See [phone results](Benchmarks/Granite/RESULTS.md#iphone-two-pass-follow-up)
and the [memory budget](Benchmarks/Granite/RESULTS.md#two-pass-offline-memory-experiment).

Treat the model directory as one bundle: callers supply one path, while the
59 Core AI assets, tokenizer, embeddings and optional Silero are internal details.
Separate assets give the current runtime an individual cache-recovery boundary:
it can invalidate and rebuild the asset whose functions failed to load. They
also let unchanged components retain their source identity across updates.
This does not establish a requirement for exactly 59 assets, or an inference
advantage over putting the same functions in one container. An archive can be
the download unit without changing those internals; the current CLI expects an
extracted directory, not an archive. See the [AoT and preparation experiments](Benchmarks/Granite/RESULTS.md#ahead-of-time-compilation-on-m3).

## Swift library

Add `.package(path: "../Glade")` and the `Glade` library product to a
Swift package, or add the local package in Xcode. Lexeme uses this sibling path.

```swift
import Glade

let bundle = try GraniteModelBundle(directory: modelDirectory)
let runtime = try bundle.makeTranscriber() // .ane is the default
let vad = try SileroVAD(directory: sileroDirectory)
let session = try STTRecordingTranscriber(runtime: runtime, vad: vad)
try await session.transcribe(fileURL: audioURL) { segment in
    print(segment.text)
}
```

`GraniteTranscribing` and `VoiceActivityDetecting` allow model-free tests.
`GraniteTiledTranscriber` also accepts a single bounded PCM chunk directly.
Tiled attention retains all keys. The encoder either preserves boundary halos or
executes the entire bounded chunk without artificial tile boundaries, and
CTC/edit operations retain the checkpoint's semantics. Chunks have independent
contexts; no approximate attention window, transcript overlap deduplication, or
audio filtering is applied. Segment start/sample-count fields describe chunk
intervals. Parakeet V2/V3 and Granite 5.0 also return optional `tokenTimings`
and `wordTimings`, measured relative to the start of each chunk. Add the
segment's `startSeconds` once to obtain recording-relative times. CLI JSON
preserves these fields.

Parakeet uses TDT emission frames and predicted durations; Granite 5.0 retains
CTC nonblank run spans. Both have an 80 ms acoustic frame step. Word grouping
preserves subwords and UTF-8 boundaries; TDT punctuation follows the preceding
token's end rather than extending a word across silence. These are native
decoder alignments, with frame-level precision, not a forced-alignment pass.
`STTWordTimingPolicy` controls additional alignment work across offline models:
`.notRequested` avoids an extra model pass, `.requested` keeps native timings
or uses the supplied aligner when they are unavailable, and `.highQuality`
prefers the supplied aligner. Native timings may still be returned with `.notRequested`.
Granite 4.1 NAR, Cohere and Qwen3-ASR require a separate pass for word timings.
Supply an aligner through `STTForcedAlignment`; missing alignment assets fail clearly when needed.
Outside Qwen's qualified language coverage, both timing requests retain native
timings when available and otherwise attempt Qwen alignment on a best-effort
basis. Advertised language coverage is not an architectural restriction.

`MFAForcedAlignerBundle.alignment()` provides English GMM/HMM alignment using
the original acoustic weights and dictionary, without neural specialization.
For an incomplete decoder path, MFA retains the verified word prefix and can
estimate a small remaining tail: at most 10% of display words and 10% of audio
duration in each bounded window (60 seconds by default). There is no fixed word
limit on recovery. Larger failures retain native timings, or leave the
transcript intact without timings. `STTFallbackWordAligner` also accepts a lazy
second aligner, such as an already-installed Qwen bundle, before this native
fallback. It releases the primary model before loading the second and never
turns cancellation into a successful result.

```swift
let alignment = try QwenForcedAlignerBundle(directory: alignmentURL).alignment(language: "en")
let recording = try STTRecordingTranscriber(runtime: recognizer,
    wordTimings: .requested, alignment: alignment)
try await recording.transcribe(fileURL: audioURL) { segment in
    // segment.wordTimings are relative to this segment, not the whole file.
}
```

Recording sessions preserve each recognizer's batching/two-pass scheduling,
unload its weights, then reread bounded audio ranges for alignment. They retain
only transcript metadata between passes, with no audio spool file. The PCM-only
`transcribe(pcm:wordTimings:alignment:)` overload is also available on every
offline recognizer. Streaming Nemotron accepts `.notRequested`/`.requested`
and returns native emission timings; `.highQuality` requires an offline pass.
Native RNN-T emission times include model delay and should not be confused with
forced-aligned boundaries. See the [timing qualification](Benchmarks/Alignment/README.md).

The [Qwen Core AI bundle](https://huggingface.co/coder543/qwen3-forced-aligner-coreai)
aligns the 20-second Moon-speech excerpt in **0.098 s** and the full recording in
**7.123 s (154×)**, using Cohere's existing 36 supplied-text chunks of at most
35 seconds. These are three-run warm medians on the M3, excluding recognition,
loading and file decoding. A single nearly four-minute input instead runs at
**35×**, preserving full global attention through cached prefill. The sampled
process footprint is approximately 0.57 GiB for the chunked recording and
2.14 GiB for the long-context check, excluding system inference services.
All 294 graph calls in the long-context trace contain ANE predictions, with no
GPU intervals. First observed sequential preparation of the current bundle took
13 min 13 s; a warmed model load took 0.082 s plus 0.28 s host initialization.
See [authoring and numerical qualification](Models/QwenForcedAligner/README.md).

Silero is public through `VoiceActivityDetecting` and `SileroVAD(directory:)`.
Use CPU execution by default. `STTSpeechActivity` supplies streaming hysteresis;
the live bundle processes eight original 32 ms frames per 256 ms update. Keep
one detector instance across updates and reset it only for a new recording.
The [small live VAD bundle](https://huggingface.co/coder543/silero-vad-coreai)
includes runtime metadata, an MIT license and SHA256 checksums.

## Models and development

- [Optimization lessons](Models/OPTIMIZATION_LESSONS.md): what worked, failed,
  and required special care across the speech models.
- [AoT experiments](Benchmarks/AOT.md): offline ANE compilation, native parity,
  warm performance and remaining first-use preparation.
- [Granite 4.1 NAR authoring](Models/GraniteNAR/README.md) and
  [benchmarks](Benchmarks/Granite/README.md): FP16 and W8A16,
  with reusable tiles sharing one weight bundle across recording lengths.
- [TurboCTC export and benchmarks](Benchmarks/GraniteTurboCTC/README.md): dedicated
  strided CTC encoder, shared input shapes, and matched transcribe.cpp comparisons.
- [Silero export](Models/Silero/README.md): recurrent VAD in Core AI, preserving
  state across 32-ms frames. Model source and revision are pinned.
- [Parakeet V2 export and benchmarks](Benchmarks/Parakeet/README.md): specialized
  FastConformer with full finite Fourier attention and CPU or Core AI TDT decoding.
  The separate [five-minute experiment](Benchmarks/Parakeet/LONG_CONTEXT.md)
  measures full-context accuracy, speed and memory against the short bundle.
- [Cohere Transcribe](Models/Cohere/README.md): specialized 48-layer Conformer
  encoder and fused cached Transformer decoder. Both prefer ANE; independent
  chunks share decoder weights through batching. [Measurements](Benchmarks/Cohere/README.md)
  include an independent FP32 oracle and the exact transcribe.cpp framework used by Lexeme.
- Parakeet TDT V3 uses its own checkpoint and 8,192-token vocabulary.
  The FP16 graph returns partition/local token-ID pairs to avoid rounding IDs.

Run `swift test --jobs 2` for model-free library tests. Real model measurements
are explicit benchmark commands and are not part of routine tests. Keep builds,
model benchmarks, and simulator sessions sequential. Do not commit model weights,
audio recordings, compiled caches, or raw Instruments traces.

Apple's Core AI tools are currently beta. Model compilation is cached per
application and OS version. First compilation, cached loading, and transcription
latency are distinct costs; a successful conversion is not evidence of efficient
ANE execution. See the trace methodology in the benchmark documentation.
The earlier fixed-shape regular-file CLI check took roughly eight minutes on
first use and 3.51 seconds on a cached relaunch for a 20-second recording.
The newer five-shape editor took 17.9 minutes to prepare in the benchmark process;
the final optimized bundle subsequently loaded from cache in 0.86 seconds.
These are different preparation/cache states, separate from warm inference.
Later experiments also encountered cached assets whose underlying ANE programs
were missing. The runtime retries through the public cache API, but rebuilding
can take many minutes. Stable cache retention remains an unresolved startup issue.

`STTModelCache.placement(for:options:)` reads compiler metadata only after a
successful load with those options in the current process. Before that it returns
unknown. Starting another load or deleting its cache entry invalidates that
evidence; neither reports nor warnings are persisted. `loadedAssets(in:)` lists
this session's successfully loaded assets for clients displaying placement checks.
Compiler metadata describes placement intent, not measured hardware occupancy.

## Published model assets

The W8A16 shared-shape Granite assets are available under Apache-2.0 at
[coder543/granite-speech-4.1-2b-nar-coreai](https://huggingface.co/coder543/granite-speech-4.1-2b-nar-coreai),
revision `ea76160e50e1192156dd1811e29d2079e5d12fda` (about 2.73 GB).
This Granite-only distribution omits optional Silero. Apple's
`coreai_torch.debugging.debug_info.strip_debug_info` removed export source
metadata; all 59 graphs were reloaded and their signatures and operation
statistics compared before publication. Remote file sizes and Git/LFS hashes
were checked against the included SHA-256 manifest. The unstripped benchmark
artifacts remain separate; removing debug metadata changes artifact hashes.


New source-only releases (no AoT compiled assets):

- [Granite 5.0 TurboCTC](https://huggingface.co/coder543/granite-speech-5.0-470m-turboctc-coreai), Apache-2.0,
  revision `ac4a39c1bb2c4312bfa8f8887b39231c48a056a5`.
- [Cohere Transcribe](https://huggingface.co/coder543/cohere-transcribe-coreai), Apache-2.0,
  revision `5277734f3a59cb6997caea8b05451191d518d775`.

- [Parakeet V2 fast and quality](https://huggingface.co/coder543/parakeet-v2-coreai), CC-BY-4.0,
  revision `a2bf033b82f0c6f019b4e1b70a0f0398dc7af32e`. Download only the desired
  `fast/` or `quality/` directory; each contains its own runtime assets and license.
- [Parakeet V3 fast and quality](https://huggingface.co/coder543/parakeet-v3-coreai), CC-BY-4.0,
  revision `3bb52787a26e0c4fed2000949bb5682f822497f6`. The same per-profile layout
  applies. The quality host must honor `subsampling_output_scale` in its metadata.

```sh
hf download coder543/parakeet-v2-coreai \
  --revision a2bf033b82f0c6f019b4e1b70a0f0398dc7af32e \
  --include 'fast/*' --local-dir ./parakeet-v2
.build/release/glade --model ./parakeet-v2/fast recording.wav
```

AoT is excluded because the successful offline builds still required roughly
10–11 minutes of first-use device preparation and had essentially unchanged
warm inference performance. Source assets and experiment evidence remain;
generated `.aimodelc` directories were removed. See [AoT results](Benchmarks/AOT.md).
