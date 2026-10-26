# GladeDemo

A SwiftUI speech playground for iOS 27 and macOS 27 on Apple silicon. Open
`GladeDemo.xcodeproj`, select the GladeDemo scheme, and choose My Mac or an iPhone.
SwiftModelHub is resolved as a package dependency. Core AI inference needs a
physical iPhone; simulator builds support the interface and Core ML.
The default iOS target uses ordinary development signing; it does not require an
Increased Memory Limit provisioning capability. MOSS remains unqualified on the
8 GB iPhone tested here; its Mac path is supported.

ASR records into a disk spool or opens an audio file. Offline models transcribe
when recording stops; Nemotron provides inline live updates, using quality-only
catch-up while behind. Results include selectable/copyable text, sharing, JSON,
independent results from every downloaded word aligner, TDT/CTC for 110M, optional
Silero VAD and speaker analysis. Ultra keeps its native VAD/chunking. Recorded
audio stays available for Transcribe Again with other models and options. Model
selectors show downloaded models; Settings contains the full download catalog.

TTS accepts direct text or UTF-8/UTF-16 files. All models use the normal text API.
Kokoro includes all eight trained languages and 54 voices. English, Japanese and
Mandarin use native Misaki paths; the other languages use permissive pronunciation
data and Charsiu inference. Paradee uses the American English Misaki path.
Pocket supports the original seven independent language profiles and six smaller
English variants: 18.2M, 6.9M and 1.9M, each with base and reward-finetuned weights.
English variants include the official Alba and Anna presets; every profile also
includes the four LibriSpeech/Kokoro sample voices. Glade's library and CLI can
encode an audio reference natively with each checkpoint's voice encoder and reuse
its conditioning across requests. The demo's voice menu selects the bundled
presets and samples.
Streaming RTFx uses
active generation time, with initial preparation and playback waits separate.
Voice menus use the bundle's built-in voices and the included LibriSpeech/Kokoro
examples. MOSS-TTS v1.5, Local Transformer and Nano offer Reader A, Reader B,
Kokoro Heart and Kokoro Adam, alongside an explicit Unconditioned choice.
Kokoro, Paradee and Pocket require a selected voice and do not offer Unconditioned.
Ming 3.0 TTS 0.5B accepts ordinary text in Chinese, English, Japanese, Korean,
German, French and Spanish. Its voice menu includes the upstream Chinese and
English presets, the same four example voices, and Unconditioned. Options exposes
emotion, delivery, dialect, voice-design and instruction tasks. Custom tasks
replace the native-voice selection rather than combining conflicting controls.
The language selector remains available when a language has no native preset.
Ming Tiny offers the documented Chinese and English presets, seven language
choices for reference-conditioned speech, and the four example recordings.
Kokoro Heart is the default for models that support voice cloning; the other
recordings and native presets remain selectable. Both Ming models use a
six-second Heart reference generated from original text.
Standard mode requires a preset or reference. Speaking Instruction also offers
Unconditioned; emotion, delivery and dialect use a reference speaker.
Switching modes preserves each voice selection. Voice Design uses its native
masked speaker slot. Tiny emits complete utterances, and its phased mode
releases language mappings before waveform decoding. The library and CLI also
expose its native paralinguistic and ordered multi-speaker tasks.
Complete generation saves a WAV; streaming starts playback and generates
ahead of its playback position. Adaptive startup/refill targets use the observed
source sequence rate, excluding initial preparation and full-buffer idle time.
Queued streaming audio drains through the same player after generation finishes;
it is not interrupted to reopen the saved WAV. The player supports pause/resume
and seeking once generation completes. Audio and input text can be copied/shared. Phased/resident
execution, speed where supported, and English MFA timings are selectable. Glade
automatically batches independent work while preserving each model's dependencies.
English word following is enabled by default and downloads MFA when needed.
The input area highlights the currently spoken word and follows playback and
seeking. Its pencil button returns to editing. Word following can be disabled
in Synthesis options and is currently limited to English.

Settings manages independent demo downloads through SwiftModelHub, resolving
latest Hugging Face main once per transfer and verifying file hashes. Updates
compare runtime files, so README-only changes do not request a weight download.
Languages can be selected independently from the bundle's published file groups.
An initial download selects the user's current language when supported, or the
sole language when there is only one. The language chooser appears only when a
multilingual model has no matching language; its Languages action remains
available for managing downloads afterward. Adding a language and updating
reuse unchanged shared files after SwiftModelHub checks their HF checksums.
Removing a language retains resources needed by other installed languages.
Model actions include metadata, preparation/placement inspection, and clearing a
single model's preparation cache. Source weights and the demo's outputs are kept
in its own Application Support directory. No App Group is required.

ASR benchmarks use a chosen file or download the 18-minute JFK “We choose to go
to the Moon” speech. TTS uses the same ordered text submissions at each real lane
cap. Both warm up and save the median of three measured passes. TTS can compare
complete/streaming and resident/phased policies; streaming benchmark demand
consumes PCM immediately, without playback sleeps. MOSS records peak actual lanes
and KV allocation bounds. Initial preparation is separate; phase reloads remain
inside the phased runtime. Previous measurements persist and can be shared as JSON.

The compiled Core ML 110M profile is included. Downloads select `coreml-macos/`
on Mac and `coreml-ios/` on iPhone. The runtime loads `.mlmodelc` graphs directly;
first use can still include device specialization. The other published Core ML
archives target watchOS and are not selected by this iOS/macOS catalog.

## Example resources

[`../GladeTools/Sources/GladeTools/Resources/Voices`](../GladeTools/Sources/GladeTools/Resources/Voices) contains two unmodified CC-BY-4.0 LibriSpeech
utterances and two newly generated Kokoro examples. The manifest includes reader,
corpus, license and source attribution; Kokoro's example input texts are recorded.
Each MOSS model has its own pre-encoded conditioning for these samples, verified
against its declared codec revision and the reference audio fingerprint when
loaded. Selecting a MOSS sample uses that cached conditioning.
Ming encodes the example audio with its exact transcript into reusable acoustic
conditioning. The manifest retains each transcript and its source.
`Scripts/prepare-example-voices.py` reproduces Local Transformer and Nano's
sample encodings using their original FP32 codecs. Model weights are
not bundled with the app. Notices are available in Settings.

## Validation

```sh
# From the repository root, run these sessions sequentially.
swift test -c release --no-parallel --jobs 4
swift test --package-path GladeTools -c release --no-parallel --jobs 4
# Demo lifecycle, history and disk audio: model-free native tests.
swift test --package-path GladeDemo --no-parallel --jobs 4
```

These tests do not start microphones, download weights or run inference.
`Scripts/generate-project.py` reproduces the checked-in project. Build/test/model
sessions run sequentially. Real-model qualification is explicitly invoked from
the separate `glade` CLI; the app does not depend on that executable.
