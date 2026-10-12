# Swift synthesis interfaces

`TTSSynthesisSession` supplies the same two interfaces for every supported TTS
model. `offline` generates eagerly; `online` generates ahead of a reported
playback position. Both deliver ordered audio by default, await the receiving
callback for backpressure, and support cancellation. Neither starts Python.

`TTSAudio.pcm` is frame-major interleaved PCM. Respect both `sampleRate` and
`channels`; duration counts audio frames, not the number of scalar samples.
MOSS Local Transformer v1.5 produces 48 kHz stereo; the other current backends
produce mono. MFA downmixes stereo only for alignment, preserving delivered PCM.

```swift
let session = TTSSynthesisSession(synthesizer) // any TTSSynthesizing
let requests = [TTSRequest(.text(text))]

// Eager conversion. Persist each chunk without retaining a whole book in RAM.
_ = try await session.offline(requests, execution: .phased()) { chunk in
    try await audioStore.append(chunk.audio)
}

// Interactive playback. Keep a contiguous cushion of generated audio.
let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 60, highWaterSeconds: 300)
let updates = await buffer.updates()
let generation = Task {
    _ = try await session.online(requests, buffer: buffer, execution: .overlapped) { audio in
        try await audioStore.append(audio)
    }
}
try await buffer.updatePlaybackPosition(seconds: playbackPosition)
// Observe updates in the UI; generation.cancel() joins backend work and stops.
```

Every supported model accepts `TTSInput.text`. Kokoro and Paradee include the
Misaki frontend assets in their distributions. English includes spaCy
tokenization/POS, contextual lexical processing, number handling and the original
American English BART fallback. Kokoro also supplies Japanese and Mandarin native
paths and permissive pronunciation backends for its other trained languages.
English pronunciations are resolved before choosing chunk cuts. Pocket and MOSS
tokenize text internally.
Explicit `.phonemes` remains an input option for Kokoro/Paradee diagnostics.

Headline TTS benchmarks start from ordinary text and include phonemization,
chunk planning and audio generation. Preparation and deliberate playback waits
are reported separately. Precomputed-phoneme controls measure the backend only.

The common session plans source-preserving chunks within native token capacities.
Kokoro/Paradee retry only token/acoustic-capacity failures with smaller parts,
before delivering PCM for that unit. Ordinary inputs retain their full context;
numerical failures still propagate. Low-level `synthesize(phonemes:)` retains its
strict shape behavior for authoring controls. `TTSRequest` also supplies voice, language, speed
and seed. Unsupported voice/speed/input combinations produce explicit errors.
`TTSAudio` is mono Float PCM plus sample rate. A session rejects invalid PCM,
changing sample rates, duplicated or unordered output, and late callbacks.

## Scheduling and memory

Online mode stops admitting new work at the high watermark, finishes generation
and waveform rendering for **every admitted sequence**, then waits until the
playback cushion crosses the low watermark. It does not park nearly finished
sequences while asleep. A recovery suffix needed to close a gap ahead of admitted
later work also finishes before sleeping. The final cushion can exceed the high
watermark by the remaining work in that batch. There is no separate short-output
latency preset: incremental audio can arrive while a long-context unit is still
being generated.

The buffer's `updates()` sequence reports the contiguous delivered range, the end
of fully completed units, playback position, and generation state. Undelivered
recovery audio and future units behind a gap are excluded. The app owns storage,
playback, and seeks within retained audio. The library does not invent timestamps
for future chunks whose preceding durations are unknown. A controller belongs to
one run; cancelling or completing the run closes its status sequence.

`TTSPlaybackBuffer(adaptive: .standard)` opts into bounded throughput-aware
startup and refill targets. Status includes `startupReady`,
`recommendedStartupSeconds`, current watermarks, and `observedPlayableRTFx`.
The app can wait for readiness before starting playback. Observations use the
source sequence's playable output rather than aggregate batch throughput, exclude
initial preparation and playback-demand waits, and include recurring phase loads.
Slower production raises the cushion; faster production relaxes it gradually.
Custom `TTSAdaptiveBufferPolicy` ranges bound latency and storage. The original
fixed-watermark initializer, including its 60/300-second defaults, is unchanged.
Below 1× production, a bounded cushion cannot guarantee uninterrupted playback
without an estimate of remaining audio duration.

`.overlapped` keeps weights resident and permits stage overlap where implemented.
`.phased(minimumAudioSeconds: 10.24)` releases weights at a supported boundary.
For MOSS this is a block of codec frames, with a smaller flush allowed at the end
of a unit. For the smaller models the boundary is a completed utterance/batch;
they unload between those units. Phased mode does not switch models per generated
token. The same policy works through both public interfaces; it does not promise
identical execution machinery or a speedup on every backend.

| Runtime | Product | Native input | Batching | Online audio | Phased boundary |
| --- | --- | --- | --- | --- | --- |
| Kokoro | `Glade` | Text / phonemes | Exported vocoder batch capacity | Completed utterances | Utterance batch |
| Paradee | `Glade` | Text / phonemes | One utterance | Completed utterances | Utterance |
| Pocket | `Glade` | Text | One utterance, native codec frame blocks | Incremental PCM | Utterance |
| MOSS | `GladeMOSS` | Text | Dynamic GPU lanes, bounded by KV budget | Incremental PCM with recoverable tail | Codec blocks |
| MOSS Local Transformer | `GladeMOSS` | Text | Offline GPU lanes, bounded by KV budget | Single-lane incremental PCM; runout recovery unavailable | Codec blocks |

`await session.capabilities` describes the instantiated backend. MOSS alone
currently overlaps GPU generation with ANE rendering. Local Transformer keeps
generation and rendering serial even when both stages remain resident. Kokoro batches compatible
voice/speed units without mixing their histories; each unit keeps its own seed.
Pocket preserves its native text chunker. Different native input/shape constraints
remain explicit instead of being hidden behind a universal numerical pipeline.

Offline clients can select `.completionOrder` to persist finished units early.
Each `TTSOutputChunk.order` is a source path: request index followed by any split
or recovery indices. Sorting those paths lexicographically reconstructs submission
order. Online delivery always follows source order. Callback completion means the
client has accepted the audio; already delivered PCM is never silently retracted.

Use one session per active synthesizer. Do not concurrently use its backend from
another session or direct API. `prepare()`, `synthesize(_:)` and `unload()` remain
available for simple single requests and model-specific diagnostics. Run metrics
from the shared session include loading, callbacks and intentional playback waits;
they are not pure inference speed measurements.

## Word highlighting, page turns and seeking

Both interfaces accept optional `wordAlignment`. MFA aligns the generated audio
to the supplied words; it does not recognize speech or require Core AI
specialization. The caller supplies its already downloaded English MFA bundle.
Without this option, synthesis performs no alignment work.

```swift
let alignment = try TTSWordAlignment(mfa: englishMFABundle) { update in
    // Append these words to an index keyed by update.order and sourceRangeUTF16.
    // For ordered playback:
    // seekTime = update.audioOffsetSeconds! + word.startSeconds
    // Highlight word.sourceRangeUTF16 in update.sourceText.
    await wordIndex.append(update)
}
_ = try await session.online(requests, buffer: buffer, wordAlignment: alignment) { audio in
    try await audioStore.append(audio)
}
```

Each word includes its exact UTF-16 range in `sourceText`, and its start/end time.
This supports highlighting, advancing pages at their word boundaries, and tapping
a word to seek. Times are relative to the reported source scope; adding
`audioOffsetSeconds` places them on the concatenated playback timeline. Ordered
runs scope updates to the original request, even when the backend splits it or
recovers an unfinished suffix. Offline completion-order runs scope timings to
the returned chunk path and leave the absolute offset nil until its preceding
chunks' durations are known.

Streaming updates contain **new, stable words only**. Already reported words do
not move. The default update interval is five seconds of newly available audio,
with a short acoustic tail withheld from word commitment. Audio callbacks are not
held waiting for a complete sentence or generation unit; timings can trail the
latest PCM, so a player that needs highlights from its first word should buffer
until those timings arrive. The aligner retains at most one bounded acoustic
window, rather than a book's entire waveform. `isFinal` closes a source scope;
`complete` distinguishes complete coverage from an unavailable/partial alignment.
Alignment failures report `unavailableReason` and preserve usable generated audio.
Cancelling a run or throwing from a client callback still stops the run.

Text-based inputs already provide their original words. For Kokoro or Paradee,
supply them as `TTSRequest(.phonemes(ipa), spokenText: originalText)`. Phonemes
alone cannot recover spelling or source positions. Ordered runs can align across
internally split phoneme units. If requesting completion-order output and timings,
supply prechunked phonemes with matching text per request: a later phoneme-only
subchunk has no reliable orthographic source map on its own. Missing text and
non-English requests report alignment as unavailable; they do not block synthesis.

`TTSRunMetrics.wordAlignmentSeconds` records time inside MFA calls, including its
first model load. It excludes PCM writing and is not the total synthesis latency.

## Verification

Model-free tests cover source ordering, partial batches, missing/duplicate results,
invalid PCM, rate changes, phase release, callback backpressure, cancellation,
reusing a session after failure, late callbacks, buffer hysteresis and seeking,
Unicode-safe splits, and wrapping per-unit seeds. MOSS adds delayed-codebook,
runout/recovery, cache-state and gap-closing admission tests.

`tts-session-bench` explicitly exercises the common interfaces with real bundles.
Its `--online` test uses a simulated player that advances after each pause, so its
results qualify demand control, not power savings. Numerical and audio controls
are recorded separately from model-free tests.

See [Kokoro](Kokoro/README.md), [Paradee](Paradee/README.md),
[Pocket](Pocket/README.md), and [MOSS's Swift runtime](MOSS/Swift.md).
