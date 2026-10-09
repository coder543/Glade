# Native Swift MOSS synthesis

`GladeMOSS` is an optional Swift package product. It runs the quantized MOSS
language model through Apple's Swift MLX API on the GPU and renders audio through
the qualified Core AI codec groups on the ANE. It does not invoke Python or a
subprocess. Existing `Glade` clients do not link the optional MLX runtime.
Mac qualification is recorded in the linked benchmark reports.

```swift
import Glade
import GladeMOSS

let bundle = try MOSSModelBundle(
    languageDirectory: languageWeightsURL,
    codecDirectory: coreAICodecURL)
let synthesizer = try MOSSSynthesizer(
    bundle: bundle,
    budget: MOSSGenerationBudget(
        maximumGeneratedPositions: 5_000,
        targetSpeechSeconds: 300),
    maximumBatchSize: 2)
try await synthesizer.prepare()
let audio = try await synthesizer.synthesize(TTSRequest(.text(text)))
// audio.pcm is mono Float PCM; audio.sampleRate is 24,000 Hz.
try await synthesizer.unload()
```

Use the shared `TTSSynthesisSession.offline` and `.online` interfaces for multiple
texts, ordered delivery, playback buffering and execution policy. See
[the common Swift synthesis contract](../TTS.md). The same client code also works
with Kokoro, Paradee and Pocket, using each model's native input representation.

The multilingual v1.5 checkpoint shares its tokenizer, transformer and audio
codec across all 31 upstream languages. Set `TTSRequest.language` to the upstream
language name, such as `"French"`; no extra phonemizer or language weights are
needed. English synthesis is qualified here. Small French, Spanish, German and
Arabic [functional checks](../../Benchmarks/MOSS/Multilingual-2026-10-09.md)
exercise the same Swift path, with additional Mandarin, Japanese and Thai
samples. Some foreign-language number readings remain ambiguous through ASR;
pronunciation and long-input budgets are not comprehensively qualified. MFA
timings and prefix recovery are English-specific.

Each MOSS unit keeps its entire prompt and generated language history. Units
share weight reads during batched decoding; they never share attention history.
Finished lanes leave the actual tensor batch and new units enter while other
streams continue decoding. The KV budget can reduce the number of active lanes.

Offline `.completionOrder` delivery supplies stable source paths for writers that
can persist later completions early. Default source-order delivery holds them
until preceding units arrive. Both code queues and rendered reorder buffers are
bounded. Cancellation joins the codec worker before returning.

`.phased()` saves active KV caches, prompt state and random state, releases the
language model, renders through the codec, and remaps the language weights before
continuing. `.overlapped` keeps weights resident and runs one codec job alongside
GPU generation. The latter is an available strategy, not a universal speed claim:
the measured long control showed little net throughput improvement.

## Incremental audio and playback demand

`TTSSynthesisSession.online` delivers PCM while
the current text unit is still generating. The complete text context remains in
the language model. The codec carries its causal attention history across blocks;
it does not decode each block as a separate utterance. Only fully populated
32-codebook frames reach it. Its state costs 83 MiB for this bundle, and the
ordered streaming path keeps one such state for the next unit in playback order.

`TTSOnlineOptions` defaults to 1.28 seconds per delivery block (16 codec frames of
audio) and an eight-second **unsent** tail. The tail reserve grows over the final
512 generation positions of a standard 5,000-position unit. These controls do
not reduce the text-context target or force an earlier text split. With an English
MFA recovery instance, a runout can trim to a verified sentence or word boundary
inside the retained audio and enqueue only the unspoken source suffix. A cut
before already delivered audio is rejected; the stream never hides such a failure
by replaying speech the client already received.

Both execution policies support incremental audio. `.overlapped` renders codec
blocks concurrently with generation. `.phased()` accumulates at least 128 frames
(10.24 seconds of audio) before switching stages, except for a final remainder.
Codec history survives weight release; only the current source unit holds that
history. The benchmark retains a serial resident control for qualification. In the 20.48-second codec control, both 16- and 64-frame streaming
calls produced exactly the same waveform as complete-unit decoding. The fixed
64-frame graph makes small blocks less efficient: 6.79× versus 22.02× codec RTFx.
This is codec throughput, not full synthesis throughput.

For book-length input, the app can bound generation ahead of playback:

```swift
let session = TTSSynthesisSession(synthesizer)
let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 60, highWaterSeconds: 300)
let updates = await buffer.updates()
let generation = Task {
    _ = try await session.online(
        [TTSRequest(.text(bookText))], buffer: buffer, execution: .overlapped
    ) { block in
        // Promptly accept/store this immutable PCM in the app's audio queue.
        try await audioStore.append(block)
    }
}
// Observe `updates` in a UI task. Report the player's actual position separately:
try await buffer.updatePlaybackPosition(seconds: playbackPosition)
// Cancel `generation` to terminate the request.
```

The buffer controller exposes an `AsyncStream<TTSBufferStatus>` containing the
contiguous delivered range, the end of completed units, playback position and
generation state. At the high watermark, the runtime stops admitting new units
and finishes those already underway. It then awaits playback demand without
polling. Crossing the low watermark resumes admission. Existing work can take
the buffer beyond the high watermark; that is intentional so a partially generated
batch does not need to be discarded. Resident mode keeps weights while waiting; phased mode releases them. Neither
mode schedules language or codec inference while awaiting playback.

The app owns playback and storage, and can seek within audio it has retained.
The synthesizer does not predict absolute seek positions for later chunks whose
predecessors have unknown durations. Future completions remain internal until a
contiguous prefix is available. The separate offline interface generates eagerly and can deliver complete units
out of order when requested. A buffer controller belongs to one online run.

Generation RTFx and playback headroom are different: uninterrupted playback
requires the current source sequence to advance sufficiently fast. Aggregate
batched throughput helps fill the buffer and then lets inference become idle.

Both shared interfaces accept optional English MFA word alignment. It maps
generated audio back to exact source ranges for highlighting, page turns and
word seeking. Online timing scopes retain the original request across adaptive
splits and recovered suffixes. See [word timing semantics](../TTS.md#word-highlighting-page-turns-and-seeking)
and the [real-model controls](../../Benchmarks/TTS/SharedInterfaces.md).

The codec independently offers `.resident`, `.whileRendering` and `.perGroup`
policies. The last holds just one of the seventeen Core AI groups at a time,
retaining causal caches between calls. Its waveform matched the resident codec
bit for bit in the 20.48-second control, with higher render latency.

## Mapped language weights

The original safetensors loader allocates MLX buffers and reads every shard into
them. It also fuses and rescales arrays at load time. The mapped export writes those exact runtime tensors once, without further quantization:

```sh
swift run -c release moss-tts-bench \
  --model /path/to/language-weights --codec /path/to/coreai-codec \
  --export-mapped /path/to/mapped-language --output /path/to/export-log
```

The result contains `weights.bin`, `mapped-weights.json`, configuration and the
tokenizer. Each tensor begins at a 16 KiB boundary. The runtime uses a read-only
shared file mapping
and MLX's public pointer-backed array API, which creates a Metal buffer without
copying its contents. The loader validates layout and tensor dimensions before
using them. Keep the mapped file unchanged while a model is loaded; stage updates
in a separate directory.

This avoids repeated weight copies and transformations. It does not make active
weights free: the decoder still reads most of them every step. Clean file-backed
pages may be reclaimed and faulted back in, and the first GPU call after mapping
can perform deferred work. Report mapping time separately from warmed inference.
Task physical footprint alone omits clean file-backed memory and must not be used
to claim that the model's roughly 4.69 GiB of weights disappeared. MLX logical
allocation counts are also not measurements of physical residency. Core AI owns
the codec's weight allocation; the mapped language loader does not control it.

## Budget and recovery

The default targets 3,750 audio positions (five minutes), with 34 positions of
termination allowance and a hard limit of 5,000 generated positions. Input prompt
positions are additional. A conservative rectangular KV-cache estimate includes
prompt padding, both key/value tensors and allocation rounding; the default
2 GiB cache budget can reduce the actual batch below the requested maximum.

The planner makes a conservative first-request estimate from written characters
and estimated spoken words, expanding numbers and spelling out initialisms for
budgeting. The unmodified source is retained. It also learns from sufficiently
long, similarly sized successful units. It only partitions
the next dispatch window, allowing later text to benefit from those observations.
Cuts prefer paragraphs, then sentences, and preserve every source character.
Five minutes is a planning target, not a forced speaking duration or an exact
audio-duration cutoff. Native text cleanup happens after source partitioning.

An unfinished generation is never returned as completed speech. A short-input
budget failure retries the same unit up to twice. A hard-limit failure splits
only that unit. Its replacement children finish before the planner learns from
their combined length, preventing pathological repetition from shrinking every
subsequent unit. Previously completed units are retained. Optional English MFA prefix recovery
can preserve verified speech through a complete sentence and retry only the
remaining source. A failed alignment follows the regular regeneration path if no audio from that
unit has been delivered. An online failure with no verified cut after delivered
audio is reported explicitly; previously delivered speech is never replayed.

`MOSSSynthesisPlan`, `MOSSGenerationBudget`, and `MOSSTextProcessor` live in the
main Swift library and have model-free tests. The Python implementation is a
measurement control, not the application scheduling path.

## Export and run

The language directory contains the tensor-at-a-time quantized conversion and
its tokenizer/configuration. The Core AI codec directory additionally needs
`boundary.f32` and `boundary.json`, produced once during export:

```sh
python Models/MOSS/export_swift_resources.py --codec /path/to/coreai-codec
swift run -c release moss-tts-bench \
  --model /path/to/language-weights --codec /path/to/coreai-codec \
  --text-file /path/to/text.txt --output /path/to/results --batch-size 2
```

A voice reference is an audio file, supplied through `TTSVoiceReference`; no
transcript or sidecar is required. `MOSSVoiceEncoder` applies the original
processor's loudness normalization and encodes it once. An optional content-keyed
cache stores the compact codes for later requests. The encoder is released before
loading the language model. Against the original full-reference encoder, the
qualified thirty-second fixture produces identical codes and conditioning prompt.
Forced speaking-rate control remains unsupported.
