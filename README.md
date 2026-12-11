![Glade — a sunlit woodland clearing stirred by a gentle breeze](Documentation/Assets/glade-banner.jpg)

# Glade

On-device speech for Swift apps: transcription, live captions, speaker
diarization, word alignment, voice activity detection, and speech synthesis. Glade provides model-specific runtimes built around Apple
Core AI and Core ML, with optional Swift MLX for MOSS and Ming Tiny generation, a Swift
library, and command-line tools.

Each model has its own optimized execution path. Model bundles carry the shapes,
numerical conventions, and scheduling metadata the runtime needs; applications
supply a bundle directory rather than reconstructing those details themselves.

## Getting started

Use Xcode 27 and an Apple silicon Mac running macOS 27, or a physical iPhone
running iOS 27. Selected Core ML profiles also run on watchOS 27. The package
builds for iOS Simulator, but Core AI inference requires a physical device.
Weights are downloaded separately and are not included in this repository.

Add Glade to your Swift package:

```swift
// Package.swift
.package(url: "https://github.com/coder543/Glade.git", branch: "main")

// In your target's dependencies:
.product(name: "Glade", package: "Glade")
```

Download a complete bundle from the model catalog below, then transcribe a
file. Cohere Transcribe 2.0 Nano is the balanced default for most apps:

```swift
import Foundation
import Glade

let modelDirectory = URL(fileURLWithPath: "/path/to/cohere-transcribe-2.0-nano")
let audioURL = URL(fileURLWithPath: "/path/to/recording.m4a")

let bundle = try CohereModelBundle(directory: modelDirectory)
let runtime = try bundle.makeTranscriber(language: "auto", style: .clean)
let recording = try STTRecordingTranscriber(runtime: runtime)

try await recording.transcribe(fileURL: audioURL) { segment in
    print(segment.text)
    // Word times are relative to this segment; add segment.startSeconds once.
}
```

The recording API prepares the model, reads and resamples audio in bounded
buffers, applies the bundle's chunking/batching policy, emits segments in order,
and unloads the recognizer when finished. AVFoundation-supported audio formats
are converted to mono 16 kHz PCM. Python is used for export and research tooling,
not by the application runtime.

See [Swift integration](Documentation/Integration.md) for the other bundle types,
progress callbacks, live audio, alignment, and cache handling.

### Command-line use

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
installed:

```sh
git clone https://github.com/coder543/Glade.git
cd Glade
swift build --package-path GladeCLI -c release --product glade

hf download coder543/cohere-transcribe-2.0-nano-glade \
  --local-dir ./cohere-nano
GladeCLI/.build/release/glade asr recording.m4a --model ./cohere-nano
```

The CLI also downloads/manages models through SwiftModelHub, synthesizes speech,
replays live ASR, aligns words, detects speakers and speech activity, and
benchmarks ASR/TTS. Run `glade --help` for commands and options:

```sh
glade models download pocket
glade tts --model pocket --text "Welcome to the glade." --output welcome.wav
glade benchmark tts --model moss --texts-json passages.json \
  --batches 1,2,4 --modes complete,streaming --policies overlapped,phased
```

Pass `--output transcript.txt` to write text or `--json` for JSON Lines containing
segment offsets and any available word/token timings. Output files must not
already exist. Preparation messages and diagnostics stay separate from transcript
output. Model downloads follow the latest published `main`; download one complete
profile so its weights and metadata come from the same snapshot.

## Models

Published bundles are grouped in [Glade ASR](https://huggingface.co/collections/coder543/glade-asr-6ab9c1c4380cbd8c03fd58f0)
and [Glade TTS](https://huggingface.co/collections/coder543/glade-tts-6ac8595f3da87be66fa135aa).

### Transcription

The model names link to published bundles or local conversion instructions. Export and qualification details are
under [`Models/`](Models) and [`Benchmarks/`](Benchmarks). Language coverage and
licenses are listed in each model card.

| Model | Available profiles | Word timings |
| --- | --- | --- |
| [Cohere Transcribe 2.0](https://huggingface.co/coder543/cohere-transcribe-2.0-glade) | 14 languages, verbatim or clean, automatic language detection | Native CTC and boundary refinement |
| [Cohere Transcribe 2.0 Nano](https://huggingface.co/coder543/cohere-transcribe-2.0-nano-glade) | 14 languages, verbatim or clean, automatic language detection | Native CTC and boundary refinement |
| [Cohere Transcribe](https://huggingface.co/coder543/cohere-transcribe-glade) | Multilingual, chunks up to 35 seconds | Separate alignment pass |
| [Qwen3-ASR 1.7B](https://huggingface.co/coder543/qwen3-asr-1.7b-glade) | Multilingual, 30-second chunks | Separate alignment pass |
| [Parakeet Ultra](https://huggingface.co/coder543/parakeet-ultra-glade) | Multilingual, native VAD cuts up to 30 seconds | Native TDT |
| [Fluid Speech Pro](https://huggingface.co/coder543/fluid-speech-pro-glade) | Multilingual, Verbatim/Clean, complete FrameCleaner, 30-second chunks | Native TDT |
| [Underdog Bark 3.0 Plus and Pro](Models/Bark/README.md) | English, quiet-boundary chunks up to 60 seconds | Native TDT |
| [Parakeet TDT V2](https://huggingface.co/coder543/parakeet-v2-glade) | English, `fast/` and `quality/` | Native TDT |
| [Parakeet TDT V3](https://huggingface.co/coder543/parakeet-v3-glade) | Multilingual, `fast/` and `quality/` | Native TDT |
| [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/coder543/granite-speech-5.0-470m-turboctc-glade) | English, French, German, Spanish, Portuguese, Italian, Japanese; pause-aware chunks up to 60 seconds | Native CTC |
| [Granite Speech 4.1 2B NAR](https://huggingface.co/coder543/granite-speech-4.1-2b-nar-glade) | Multilingual, staged encoder/editor processing | Separate alignment pass |
| [Parakeet TDT–CTC 110M](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-glade) | English, Fast/Quality; TDT or CTC from one encoder | Native TDT or CTC |
| [Phonon-2](https://huggingface.co/coder543/phonon-2-glade-experimental) | Experimental size/speed profiles with lossless palette storage | Native TDT |

Parakeet V2/V3 `fast/` uses 15-second chunks; `quality/` uses up to four minutes
with 45-second and four-minute input shapes. Longer context costs throughput
and preparation time, and does not guarantee better recognition on every input.
Ultra uses its own speech head to select chunk boundaries. These are distinct
policies, so speed measurements should be read alongside their accuracy controls.

### Live transcription and audio analysis

| Task | Model or implementation | Swift entrypoint |
| --- | --- | --- |
| English live transcription | [Nemotron English](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-glade), 1.12-second updates with optional 160 ms previews | `NemotronLiveTranscriber` |
| Multilingual live transcription | [Nemotron 3.5](https://huggingface.co/coder543/nemotron-3.5-asr-streaming-0.6b-glade), 1.12-second updates | `NemotronStreamingTranscriber` |
| Speaker diarization | [Nemotron 3 Diarization](https://huggingface.co/coder543/nemotron-3-diarization-glade), live/final profiles, up to eight speakers | `NemotronDiarizer` |
| Voice activity detection | [Silero VAD](https://huggingface.co/coder543/silero-vad-glade), CPU by default | `SileroVAD` |
| English word alignment | [MFA acoustic model and dictionary](https://huggingface.co/MontrealCorpusTools/english_us_arpa), native CPU runtime | `MFAForcedAlignerBundle` |
| Multilingual word alignment | [Qwen3 ForcedAligner](https://huggingface.co/coder543/qwen3-forced-aligner-glade) | `QwenForcedAlignerBundle` |

Word timing policy is explicit: `.notRequested` avoids a second pass, `.requested`
uses native timings when available, and `.highQuality` prefers a supplied forced
aligner. MFA requires no neural specialization. Qwen uses Core AI and has its own
preparation cost. See [alignment and timing semantics](Documentation/Integration.md#word-timings).
MFA compares ordinary and wider acoustic searches to detect unstable boundaries.
The fallback aligner preserves stable MFA words while resolving disputed words
with its backup or native timings. Unresolved words retain their text and carry
`isEstimated: true`; avoid using these estimates for direct speaker attribution.
See the [word-alignment evaluation](Documentation/WordAlignmentBroadEvaluation.md)
for reviewed-reference agreement and partial-transcript stress comparisons.

Selected repositories also include `coreml-watch/` bundles for Apple Watch.
These use separate `CoreML…` runtime types and retain the model-specific frontend
and state handling. See [Watch Core ML qualification](Benchmarks/WatchCoreML/README.md).
Parakeet 110M also publishes `coreml-macos/` and `coreml-ios/` distributions.
Core ML runtimes accept compiled `.mlmodelc` graphs and perform device preparation
when loading them.

### Speech synthesis

These models have native Swift runtimes. Mac qualification, export
instructions, and numerical limitations are recorded in the linked model pages.

| Model | Input | Swift product | Execution |
| --- | --- | --- | --- |
| [Kokoro-82M](https://huggingface.co/coder543/kokoro-82m-glade) | Text or phonemes, selectable voices | `Glade` | Core AI ANE/GPU and CPU recurrence/signal processing |
| [Paradee-8M v1.0 / v1.1](https://huggingface.co/coder543/paradee-8m-glade) | English text or phonemes, one voice; upstream sentence splitting and full 510-phoneme context | `Glade` | Core AI ANE/GPU and CPU recurrence/signal processing |
| [Pocket TTS](https://huggingface.co/coder543/pocket-tts-glade) | Text in seven languages, eight official preset voices | `Glade` | Core AI autoregressive generation and stateful Mimi decoding |
| [Pocket TTS small variants](Models/Pocket/README.md) | English, official and reference voices; 18.2M, 6.9M and 1.9M, with base/REFL variants | `Glade` | Core AI generation, waveform decoding and reference encoding |
| [Ming 3.0 TTS 0.5B](Models/MingTTS/README.md) | Seven languages, native voices, reference conditioning and delivery controls | `Glade` | Core AI language, flow and waveform networks; native text frontend |
| [Ming 3.0 TTS Tiny](Models/MingTiny/README.md) | Seven languages, reference conditioning and native expressive tasks | `GladeMingTiny` | Swift MLX mixture-of-experts language and speaker networks, Core AI audio networks |
| [MOSS-TTS-v1.5](https://huggingface.co/coder543/moss-tts-v1.5-glade) | Text, optional reference-audio voice cloning | `GladeMOSS` | Quantized Swift MLX generation on GPU, Core AI codec on ANE |
| [MOSS-TTS Local Transformer v1.5](https://huggingface.co/coder543/moss-tts-local-transformer-v1.5-glade) | Text, v2 reference-audio conditioning | `GladeMOSS` | Quantized Swift MLX global/local generation on GPU, Core AI stereo codec on ANE |
| [MOSS-TTS Nano 100M](Models/MOSSNano/README.md) | Text, Nano reference-audio conditioning | `Glade`; optional `GladeMOSS` voice encoder | Core AI global/local generation and stereo codec, preferring ANE |

All accept `.text` through the normal synthesis interfaces. Kokoro and
Paradee include the original Misaki pipeline and frontend assets; explicit `.phonemes` input
remains available for controlled pronunciation and numerical research. Pocket
and MOSS tokenize text internally. Ming uses each checkpoint's native text and
task conventions. The optional `GladeMOSS` and `GladeMingTiny` products link MLX;
clients using only `Glade` do not link that runtime.

Export and native usage guides: [Kokoro](Models/Kokoro/README.md),
[Paradee](Models/Paradee/README.md), [Pocket](Models/Pocket/README.md), and
[MOSS](Models/MOSS/Swift.md), and [MOSS Local Transformer](Models/MOSSLocal/README.md).

[`TTSSynthesisSession`](Models/TTS.md) provides a shared interface: `offline`
generates eagerly, while `online` generates ahead of a reported playback position
and pauses when its buffer is full. Both deliver audio in source order by default,
await callbacks for backpressure, support cancellation, and accept optional MFA
word alignment for highlighting, page turns, and word seeking. Phase switching
can release weights between stages; overlap is available where the model supports it.

```swift
let bundle = try PocketModelBundle(directory: modelDirectory)
let synthesizer = try PocketSynthesizer(bundle: bundle)
let session = TTSSynthesisSession(synthesizer)
let requests = [TTSRequest(.text("Welcome to the glade."))]

_ = try await session.offline(requests, execution: .phased()) { chunk in
    // Store or play PCM using chunk.audio.sampleRate and chunk.audio.channels.
}
```

See [the synthesis API](Models/TTS.md) for online playback buffering and timing
semantics, and [the shared-interface controls](Benchmarks/TTS/SharedInterfaces.md)
for ordering, recovery, phase-switching, and PCM comparisons. MOSS codec outputs
retain the measured FP16 conversion differences from the original FP32 decoder;
phone qualification is not claimed.

## Performance

The table below uses JFK's **“We choose to go to the Moon”** speech: a 20-second
excerpt and the full **18 minutes 15 seconds**, on an **iPhone Duo** (A20 Pro,
12 GB) and an **iPhone 15 Pro Max** (A17 Pro, 8 GB), both running Release
builds on iOS 27. RTFx is audio duration divided by processing time; higher is
faster. Phone timings include bounded WAV reading/conversion, chunking,
frontend, inference, and output delivery; preparation and warmup are excluded.
These are recorded bundle qualification results on one input, not an accuracy
ranking. Every bundle above has been measured on both devices.

| Bundle / policy | iPhone Duo, full speech | iPhone 15 Pro Max, full speech |
| --- | ---: | ---: |
| Cohere Transcribe 2.0 Nano, default batch | 2.22 s · 494× | 4.67 s · 234× |
| Cohere Transcribe 2.0, default batch | 7.55 s · 145× | 16.75 s · 65× |
| Cohere Transcribe, cuts ≤35s | 7.71 s · 142× | 16.03 s · 68× |
| Fluid Speech Pro, clean, 30s chunks | 2.32 s · 471× | 3.56 s · 308× |
| Parakeet Ultra, native VAD cuts ≤30s | 2.03 s · 541× | 3.45 s · 318× |
| Bark 3.0 Plus, quiet cuts ≤60s | 2.35 s · 467× | 4.85 s · 226× |
| Bark 3.0 Pro, quiet cuts ≤60s | 2.58 s · 424× | 5.11 s · 215× |
| Parakeet V2 fast, 15s | 1.49 s · 733× | 2.42 s · 453× |
| Parakeet V2 quality, 240s | 3.89 s · 282× | 7.19 s · 152× |
| Parakeet V3 fast, 15s | 1.50 s · 730× | 2.50 s · 439× |
| Parakeet V3 quality, 240s | 5.27 s · 208× | 8.77 s · 125× |
| Granite 5.0 TurboCTC, multilingual, cuts ≤60s | 1.47 s · 745× | 3.68 s · 297× |
| Granite 4.1 NAR, two-pass + CPU Silero (Duo) / active shapes (15PM) | 12.68 s · 86× | 40.88 s · 27× |
| Parakeet 110M TDT, 15s | 0.67 s · 1,625× | 0.85 s · 1,290× |
| Parakeet 110M CTC, 15s | 0.51 s · 2,163× | 0.70 s · 1,565× |
| Phonon-2, LUT6 profile | 1.73 s · 632× | 3.08 s · 356× |
| Qwen3-ASR 1.7B, 30s | 27.66 s · 40× | 60.11 s · 18× |

Cohere rows use each model's default recording batch (16 lanes for Nano, 4 for
the full model); single-lane results and 20-second clips are in the
[Cohere 2.0 qualification](Models/CohereV2/README.md). Fluid verbatim is within
2% of clean on both phones (482× Duo, 307× 15 Pro Max). Granite 4.1 NAR on the Duo uses the staged two-pass protocol (direct
mode is jetsam-killed at load with ~4.3 GB of resident shapes; first
specialization of all 59 assets took 1062 s); the 15 Pro Max figure is
its first active-shapes pass at nominal thermal state, with later passes
degrading thermally. Qwen on the 15 Pro Max remained in serious thermal state after
preparation. Bark's [qualification notes](Models/Bark/README.md) include exact
source-token parity on the tested cuts and separate placement captures.
The [full measurement notes](Documentation/Performance.md) retain the earlier
Mac table, streaming and diarization results, and preparation measurements.

### Apple Watch

The Core ML Watch bundles also run on Apple Watch Ultra 4 under watchOS's
foreground-only, no-increased-memory-entitlement constraints. The same full
18 minutes 15 seconds takes 4.17 s (263× real time, CTC) or 4.49 s (244×,
TDT) with Parakeet TDT–CTC 110M; first preparation on the wrist took about
58 s and cached loads about 0.9 s, and the Watch transcript differs from
Mac by one word (CTC) or one punctuation mark (TDT). Parakeet Ultra was
slower and larger: median 42.7 s (25.6×; 20-second excerpt 0.98 s) with
sampled minimum app headroom of about 108 MB during full runs. Nemotron
English streaming took 30.2 s (36.2×; excerpt 0.49 s). See the
[Watch Core ML qualification](Benchmarks/WatchCoreML/README.md) and
[110M measurements](Benchmarks/Parakeet110M/README.md) for scope, placement
caveats, and memory ledgers.

First use can be much slower than inference. Core AI specializes source assets
on the device; observed first preparation ranges from tens of seconds to many
minutes, while cached loads are often below a second. Caches can be purged or
invalidated by the OS. Offline compilation has not demonstrated a useful
first-load improvement for the tested releases, so published Core AI bundles
contain source assets. See [preparation measurements](Documentation/Performance.md)
and [AoT experiments](Benchmarks/AOT.md).
Glade also keeps a [durable preparation history](Documentation/Performance.md#durable-preparation-history)
for diagnosing slow or interrupted loads across app launches.

## Development and evidence

[`GladeDemo/`](GladeDemo) is a separate SwiftUI playground for iOS and macOS.
Its ASR, TTS and Settings tabs exercise recording/file transcription, selectable
voices, streaming and complete synthesis, analysis models, downloads, and ASR/TTS
benchmarks. TTS comparisons cover real lane limits and phased/resident policies.
Open `GladeDemo/GladeDemo.xcodeproj`; SwiftModelHub resolves as a package dependency.
See the [demo](GladeDemo/README.md) and [CLI](GladeCLI/README.md) guides for usage and validation.


- [Swift integration](Documentation/Integration.md): bundle types, live audio,
  progress, alignment, memory scheduling, and cache placement reports.
- [Swift synthesis](Models/TTS.md): online/offline audio, buffering, batching,
  execution policies, voice references, and word timings.
- [Performance and preparation](Documentation/Performance.md): measurement
  scopes, startup costs, Mac/iPhone results, and links to raw qualification.
- [Runtime comparisons](Benchmarks/Comparisons/README.md): comparisons with
  FluidAudio and other implementations, including accuracy and policy tradeoffs.
- [Optimization lessons](Models/OPTIMIZATION_LESSONS.md): graph layouts, batching,
  precision, compiler behavior, and approaches that did not help.
- [Model distribution](Models/Distribution/README.md): runtime metadata,
  snapshot consistency, checksums, and model-card provenance.
- [Todo](TODO.md): planned work, including improving the shared reference voices.

Run `Scripts/test.sh` for every model-free suite (see
[CONTRIBUTING](CONTRIBUTING.md)). Real-model benchmarks are explicit
commands; routine tests do not download or run speech models. Keep builds, test
sessions and model measurements sequential, and keep weights, recordings,
compiled caches and raw Instruments traces out of Git.

Model licenses vary by checkpoint and are included with the bundles. Native
alignment dependency notices are under [`Notices/`](Notices); review those and
the chosen model card when distributing an application.

## License

Glade's own code is licensed under the [Apache License, Version 2.0](LICENSE),
copyright 2026 Josh Leverette. Model weights are not part of this repository
and carry the license of their respective bundles. Third-party and vendored
components retain their own licenses; see [`Notices/`](Notices) and the license
files kept beside those components. License texts for components shipped in
the library are bundled with it (`MingTTSNotices`, `GladeNotices`,
`MisakiPhonemizer`); licenses for converted model bundles travel inside those
bundles.
