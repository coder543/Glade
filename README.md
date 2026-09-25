# STTCoreAI

Swift speech transcription for macOS 27 and iOS 27, using Apple's Core AI
runtime on Apple silicon. The current recognizer is **Granite Speech 4.1 2B NAR**.
The library prefers the Neural Engine. Explicit GPU scheduling is experimental
and opt-in; preference does not guarantee every operator's placement.
The shipping library and CLI use public Apple APIs only.

## Build and transcribe

Requires Xcode 27. Model weights are separate from this repository.

```sh
swift build -c release --product sttcoreai
swift run -c release sttcoreai --model /path/to/granite-bundle recording.m4a
swift run -c release sttcoreai --model /path/to/granite-bundle \
  --vad /path/to/silero-bundle --output transcript.txt recording.wav
```

The CLI decodes formats supported by AVFoundation, downmixes to mono, and uses
a persistent converter to resample to 16 kHz. Audio buffering is bounded; input
duration does not require proportionally more model memory. Plain text is emitted
one chunk per line. `--json` emits JSON Lines with text, start sample and sample
count at 16 kHz. Output files must not already exist. Preparation and diagnostics
are not mixed into transcript output.

`--chunk-seconds 30` selects a lower chunk cap; the default cap is 60 seconds.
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

On the current M3 full-recording check, corrected W8A16 with asynchronous editor
chaining transcribes 18:15 of audio in 36.51 seconds median, versus 42.01 seconds
for FP16. W8A16 keeps the small Conformer convolution output projections FP16 to
avoid an observed ANE compilation sensitivity. Both score about 2.4% WER against
the supplied JFK benchmark reference; this is one recording, not a general
accuracy claim. The full optimized trace has zero GPU intervals. CPU Silero
processes the same recording in about 0.64 seconds by itself.

A fused-only editor reaches **33.33 seconds** median with the identical JFK
transcript and boundaries. Its 59 graphs contain one copy of each editor layer;
the full-recording API handles longer recordings through bounded chunks.
The earlier full trace of these fused graphs has zero GPU intervals.
See the measured limits and cache behavior in
[RESULTS](Benchmarks/Granite/RESULTS.md#full-recording-editor-fusion).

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
Tiled attention retains all keys, the encoder preserves its boundary halos, and
CTC/edit operations retain the checkpoint's semantics. Chunks have independent
contexts; no approximate attention window, transcript overlap deduplication, or
audio filtering is applied. Segment times describe chunk intervals, not forced
word alignments.

## Models and development

- [Granite export and benchmarks](Benchmarks/Granite/README.md): FP16 and W8A16,
  with reusable tiles sharing one weight bundle across recording lengths.
- [Silero export](Models/Silero/README.md): recurrent VAD in Core AI, preserving
  state across 32-ms frames. Model source and revision are pinned.
- Cohere Transcribe and Parakeet TDT 0.6B V2/V3 are planned, not implemented.
  Encoder/decoder scheduling will be measured separately when they are added.

Run `swift test --jobs 2` for model-free library tests. Real model measurements
are explicit benchmark commands and are not part of routine tests. Keep builds,
model benchmarks, and simulator sessions sequential. Do not commit model weights,
audio recordings, compiled caches, or raw Instruments traces.

Apple's Core AI tools are currently beta. Model compilation is cached per
application and OS version. First compilation, cached loading, and transcription
latency are distinct costs; a successful conversion is not evidence of efficient
ANE execution. See the trace methodology in the benchmark documentation.
The latest regular-file CLI check took roughly eight minutes on first use and
3.51 seconds on a cached relaunch for a 20-second recording. These include
preparation and are separate from the warm inference measurements above.
