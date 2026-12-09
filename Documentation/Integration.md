# Swift integration

Glade separates model distribution from inference. Your app downloads or otherwise
provides a complete bundle, constructs its typed bundle object, and owns the user
interface and audio capture/playback. Bundle metadata is validated before loading;
do not hardcode frame buckets, scaling factors, or scheduling in the app.


Glade exposes `GladeModelCatalog` from the base library, including distribution IDs, names, repositories, profiles, and speech language metadata. Clients can discover Core AI speech entries dynamically, use the catalog’s bundle validation and runtime factory, and apply their own primary-model allowlists. Catalog metadata does not require loading weights or linking optional MLX backends.

## Offline transcription

| Bundle | Constructor |
| --- | --- |
| Parakeet V2, V3, Ultra, Phonon-2 | `ParakeetModelBundle(directory:)` |
| Parakeet TDT–CTC 110M | `ParakeetHybridModelBundle(directory:)` |
| Cohere Transcribe (all generations, including 2.0 and Nano) | `CohereModelBundle(directory:)` |
| Qwen3-ASR | `QwenASRModelBundle(directory:)` |
| Granite 5.0 TurboCTC | `TurboCTCModelBundle(directory:)` |
| Granite 4.1 NAR | `GraniteNARModelBundle(directory:)` |

Apps that treat models interchangeably should prefer the catalog factory:
`GladeCatalogModel.makeSpeechTranscriber(at:options:)` with
`STTSpeechTranscriberOptions`. Unset options take each family's default
(Cohere style `.clean` for Transcribe 2.x, timings on); the factory
forwards the knobs each family supports (locale, Cohere style/word
timings, encoder concurrency, Granite shape retention, preparation
progress) and throws on explicitly-set knobs a family cannot honor
rather than dropping them. Use the typed bundles when you need a
family-specific knob the options struct deliberately leaves typed
(experimental GPU placements, Cohere batch sizes). Either way, pass the
recognizer to `STTRecordingTranscriber`.
The 110M constructor accepts `mode: .tdt` or `.ctc`; other model-specific
arguments include language and preparation callbacks.
The [README example](../README.md#getting-started) shows a complete file request.

```swift
try await recording.transcribe(
    fileURL: audioURL,
    onPrepared: { /* Model preparation completed. */ },
    onProgress: { progress in
        // progress.phase separates loading, recognition, alignment and cleanup.
        // passFractionCompleted describes the current recognition/alignment pass.
        // fractionCompleted includes any requested alignment work.
    },
    onSegment: { segment in
        // Persist or display segments in recording order.
    }
)
```

`STTTranscribing` is the common offline recognizer protocol shared by
every Core AI speech model. It and `VoiceActivityDetecting` allow model-free fakes.
Direct `transcribe(pcm:)` requests accept a bounded mono 16 kHz Float PCM chunk;
callers using that interface manage model preparation and unloading themselves.
For long files, use the recording API rather than retaining the whole waveform.

Chunk offsets are integer samples at 16 kHz. `startSeconds` and `endSeconds`
describe each recording segment. Word and token times are **relative to the
segment's start**. Add `segment.startSeconds` exactly once for recording times.
The CLI's JSON output preserves these fields.

Recognition runs with each bundle's own context and batching policy. Optional
Silero VAD can choose pauses for supported chunkers; it does not change fixed
Parakeet V2/V3 boundaries. Cohere Transcribe 2.0 and Nano process the full
recording without Silero. The original Cohere and Qwen normally use Silero to
shorten extended pauses. Set `usesModelPauseTrimming: false` on
`STTRecordingTranscriber` to skip that pause scan. For runtimes that use VAD,
an explicitly supplied detector can still guide chunk boundaries. Capacity
retries split oversized STT chunks while preserving sample order and offsets.

## Word timings

| `STTWordTimingPolicy` | Additional work |
| --- | --- |
| `.notRequested` | No alignment pass; native timings may still be returned. |
| `.requested` | Native timings when available; otherwise the supplied aligner. |
| `.highQuality` | Prefer the supplied forced aligner in offline mode. |

Parakeet and Granite 5.0 provide native decoder timings. Granite 4.1, Cohere and
Qwen3-ASR require a separate pass. TDT/CTC timings have acoustic-frame precision;
streaming RNN-T emission times also include model delay. They are not equivalent
to forced-aligned acoustic boundaries.

For English, supply the original MFA GMM/HMM acoustic model and pronunciation
dictionary. It runs on CPU without neural specialization:

```swift
let mfa = try MFAForcedAlignerBundle(directory: englishMFADirectory)
let recording = try STTRecordingTranscriber(
    runtime: runtime,
    wordTimings: .highQuality,
    alignment: mfa.alignment()
)
```

For a Qwen alignment request:

```swift
let alignment = try QwenForcedAlignerBundle(directory: qwenDirectory)
    .alignment(language: .english)
let recording = try STTRecordingTranscriber(
    runtime: runtime,
    wordTimings: .requested,
    alignment: alignment
)
```

Recording sessions unload recognition weights before loading an aligner, then
reread bounded audio ranges from the source file. They retain transcript metadata
between passes rather than spooling the waveform. A timing request that needs
alignment without a supplied aligner fails explicitly.

MFA's bundled fallback preserves a verified prefix and can estimate an incomplete
tail limited to 10% of words and 10% of audio in each bounded alignment window
(60 seconds by default). There is no fixed three-word limit. Larger failures
retain native timings where available, otherwise keep text without timings.
`STTFallbackWordAligner` can try a lazily supplied second aligner first and releases
the primary before loading it. Cancellation remains cancellation.

Outside Qwen's qualified languages, requests keep native timings when available
and otherwise attempt alignment on a best-effort basis. `.highQuality` on a
streaming recognizer requires a separate offline pass. See
[alignment qualification](../Benchmarks/Alignment/README.md) for measured timing
accuracy and limitations.

## Live audio, diarization, and VAD

`NemotronStreamingTranscriber` retains acoustic and recurrent decoder state
between calls. `NemotronLiveTranscriber` selects quality-only or dual-preview
English execution from the installed bundle:

```swift
let bundle = try NemotronModelBundle(directory: streamingDirectory)
let live = try NemotronLiveTranscriber(bundle: bundle, lowLatencyPreview: true)
try await live.prepare()

let update = try await live.process(pcm: samples)
// Feed every buffer in order. PCM is mono 16 kHz.
let final = try await live.finish() // Flush remaining audio/lookahead.
try await live.unload()
```

With dual-mode English weights, independent 160 ms speculative text is corrected
by the 1.12-second quality stream. `lowLatencyPreview: false` runs quality only.
Single-mode weights remain usable. Final output always comes from quality; use
`policy: .catchUp` when replaying buffered audio to skip speculative inference.
Speculative sentence punctuation waits for quality confirmation.

`NemotronDiarizer` is a separate stateful audio consumer, not part of the ASR
result. Feed it audio in order, then call `finish()` to flush its right context.
Updates return eight speaker probabilities per frame, including overlaps;
matching local speaker slots to persistent identities and labeling words are
client responsibilities. Use the live/final policy from the bundle metadata.

`SileroVAD(directory:)` implements `VoiceActivityDetecting`. CPU execution is the
default. `STTSpeechActivity` adds streaming hysteresis. Keep the detector's state
across buffers and reset only at a new recording boundary.

Selected Core ML Watch profiles expose `CoreMLParakeetTDTTranscriber`,
`CoreMLNemotronStreamingTranscriber`, and `CoreMLNemotronDiarizer`. See
[the Watch experiments](../Benchmarks/WatchCoreML/README.md) for geometry,
residency, preparation strategy and measured performance.

## Speech synthesis

Use `TTSSynthesisSession` with a `TTSSynthesizing` backend for offline generation
or online generation ahead of playback. The app owns audio storage and playback;
the library delivers mono Float PCM with its sample rate. Each backend retains
its native text/phoneme conventions, batching and codec state. See
[the common synthesis contract](../Models/TTS.md) for source ordering, playback
buffer updates, cancellation, execution policies and optional MFA word timings.

`TTSRunMetrics.generationStatistics` reports decoder attempts, capped attempts
and recovery splits for that run, excluding preparation warmups and earlier
requests. Failed-generation time is `nil` when concurrent work prevents separate
attribution. Ordinary text planning does not count as a failed generation.
Cap and recovery events also append to `TTSGenerationLog.fileURL`, without text
or voice data. Short-lived tools can await `GladeDiagnostics.flushLogs()` before
exiting; synthesis itself does not wait for log writes.

MOSS uses the optional `GladeMOSS` product. Its GPU language model can batch
independent units continuously, removing completed lanes and admitting new ones.
The planner targets five-minute units with a 5,000-position generation limit;
the ANE codec can render incrementally or in phases. See
[the MOSS Swift guide](../Models/MOSS/Swift.md) for voice references, mapped
weights, runout recovery and memory controls.

## Preparation, memory, and caches

Core AI preparation can include device specialization, not just reading weights.
Expose preparation progress separately from inference progress. A compute
preference does not guarantee every operation executes on the requested device.

`STTModelCache.placement(for:options:)` reads compiler metadata only after a
successful load with the same options in the current process. Before that it
returns unknown. A new load or cache invalidation clears that evidence; placement
warnings are not persisted. `loadedAssets(in:)` lists successfully loaded assets
for this session. Compiler intent is not a hardware trace or utilization metric.

App-private specialization is the default. The optional Info.plist string
`GladeModelCacheAppGroup` selects an App Group your app is entitled to use; Glade
contains no fixed group identifier. An unavailable declared group is an error.
Shared specialization is experimental: identical iPhone Cohere graphs failed in
a shared cache while the default private cache worked. Prefer private caches
until that behavior is resolved. Downloaded weights can still share disk storage.
See [the controlled comparison](../Benchmarks/Device/shared-cache-2026-09-28.md).

Granite 4.1's whole-chunk fused bundles default to a two-pass recording schedule:
encode every chunk, unload the acoustic stage, then edit every chunk. The FP16
handoff stays in memory by default; `STTHandoffStorage.disk` is an explicit
alternative. Other recognizers use their own batched or serial schedules.
For the memory and startup evidence, see
[Granite results](../Benchmarks/Granite/RESULTS.md) and
[preparation measurements](Performance.md).
