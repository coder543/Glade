# STTCoreAI

Swift speech transcription for macOS 27 and iOS 27, using Apple's Core AI
runtime on Apple silicon. Recognizers include **Granite Speech 4.1 2B NAR**,
**Granite Speech 5.0 470M TurboCTC**, **Parakeet TDT V2/V3**, and
**Cohere Transcribe**, each with its own specialized graph/runtime.
The library prefers the Neural Engine. Explicit GPU scheduling is experimental
and opt-in; preference does not guarantee every operator's placement.
The shipping library and CLI use public Apple APIs only.

## Measured bundle performance

M3 MacBook Air, 16 GB, macOS 27. Medians after preparation and warmup; timings
include the frontend, encoder and decoding. File I/O, chunk planning and model
preparation are excluded. The audio is JFK's **“We choose to go to the Moon”**
speech: the full recording is **18 minutes 15 seconds**, and the short excerpt
is **20 seconds**. Larger RTFx means faster.

| Bundle / policy | 20s JFK | 18:15 JFK | Long RTFx |
| --- | ---: | ---: | ---: |
| Granite 4.1 NAR, shared shapes + CPU Silero¹ | 0.408 s | 21.90 s | 50.0× |
| Granite 5.0 TurboCTC, one shape, quiet chunks ≤60s | 0.119 s | 2.412 s | 454.2× |
| Parakeet V2 fast, fixed 15s chunks | 0.150 s | 1.876 s | 584.0× |
| Parakeet V2 quality, fixed 300s chunks, single shape | 1.336 s | 7.044 s | 155.5× |
| Cohere Transcribe, quiet chunks ≤35s | 0.411 s | 11.949 s | 91.7× |

Additional short-shape quality tests and independently qualified V3 rows are
in progress. The single-shape quality row intentionally pads short audio to
3,776 positions. These policies use different contexts and decoder placements;
the table compares useful transcription workloads rather than isolating model
architecture. It is one recording on one Mac, not an accuracy ranking.
¹ The Granite 4.1 row reuses the earlier paired test at fair thermal state;
its CPU Silero planning is included. The newer rows use normal thermal state.
See [release evidence](Benchmarks/RELEASES.md) and the individual model benchmarks.

On iPhone 15 Pro Max, the Granite 5.0 single-shape graph processed the complete
recording in a median **3.787 s (289×)** including file reading and chunking.
All tokens and boundaries matched the phone control. A separate trace captured
21 unique ANE predictions across 21 model calls and zero GPU intervals. The
phone prepared the source in 113.4 s and reloaded it in 0.07–0.33 s. These phone
measurements precede removal of authoring debug metadata; see the
[device qualification](Benchmarks/GraniteTurboCTC/iphone-placement-2026-09-26.json).

Device specialization is a separate startup cost. These observed preparation
times include loading and any compilation requested by Core AI, before warmup
or transcription. The compiler's underlying cache state is not fully observable;
these are measurements on this Mac, not guaranteed fresh-install times.

| Bundle | Observed preparation with specialization | Subsequent cached preparation |
| --- | ---: | ---: |
| Granite 4.1 NAR, 59 shared-shape assets (includes cache recovery) | 24 min 2 s | 0.775 s |
| Granite 5.0 TurboCTC, one shape | 1 min 28 s | 0.017 s |
| Parakeet V2 fast, one encoder shape | 33 s | 0.060 s |
| Parakeet V2 quality, one encoder shape | 10 min 7 s | 0.037 s |
| Cohere Transcribe, complete published bundle | 3 min 0.5 s | 0.110 s |

The Granite 4.1 preparation included recovery of missing editor caches;
it is not an isolated clean-install compile. Granite 4.1 measurements preceded
removal of authoring debug metadata, which preserves computation but changes
artifact identity. Granite 5.0, Parakeet and Cohere measurements use the published
source assets. Cohere's complete preparation was remeasured
after invalidating all seven assets through the public Core AI cache API,
followed by a new cached process. These timings exclude warmup and transcription.
See [preparation evidence](Benchmarks/RELEASES.md) and
[Granite 4.1 startup experiments](Benchmarks/Granite/RESULTS.md#ahead-of-time-compilation-on-m3).

## Build and transcribe

Requires Xcode 27. Model weights are separate from this repository. The library
also builds for iOS Simulator without Core AI: audio helpers and protocols remain
available, while `makeTranscriber` throws `GraniteError.unsupportedPlatform`.
Inference requires a physical Apple device.

```sh
swift build -c release --product sttcoreai
swift run -c release sttcoreai --model /path/to/granite-bundle recording.m4a
swift run -c release sttcoreai --model /path/to/granite-bundle \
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
`fast` and `quality` bundles use fixed 15-second and 300-second chunks,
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

Add `.package(path: "../sttcoreai")` and the `STTCoreAI` library product to a
Swift package, or add the local package in Xcode. Lexeme uses this sibling path.

```swift
import STTCoreAI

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
Granite 4.1 NAR and Cohere currently return no acoustic word alignment;
their chunk bounds must not be treated as word timings.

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
  revision `bbf9015e913ca3236e0ce11dbbcdedc904b0cf74`.
- [Cohere Transcribe](https://huggingface.co/coder543/cohere-transcribe-coreai), Apache-2.0,
  revision `5277734f3a59cb6997caea8b05451191d518d775`.

- [Parakeet V2 fast and quality](https://huggingface.co/coder543/parakeet-v2-coreai), CC-BY-4.0,
  revision `3f3de0108c62368132a2fa437c2a573db8b9ebe0`. Download only the desired
  `fast/` or `quality/` directory; each contains its own runtime assets and license.

```sh
hf download coder543/parakeet-v2-coreai \
  --revision 3f3de0108c62368132a2fa437c2a573db8b9ebe0 \
  --include 'fast/*' --local-dir ./parakeet-v2
.build/release/sttcoreai --model ./parakeet-v2/fast recording.wav
```

AoT is excluded because the successful offline builds still required roughly
10–11 minutes of first-use device preparation and had essentially unchanged
warm inference performance. Source assets and experiment evidence remain;
generated `.aimodelc` directories were removed. See [AoT results](Benchmarks/AOT.md).
