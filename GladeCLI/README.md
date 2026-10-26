# GladeCLI

Native command-line access to Glade transcription, synthesis, live replay,
alignment, diarization, VAD, model management, and benchmarking. This executable
is a separate Swift package; GladeDemo uses the shared `GladeTools` library and
does not invoke the CLI.

Build from the repository root with Xcode 27 on an Apple silicon Mac:

```sh
swift build --package-path GladeCLI -c release --product glade --jobs 4
GladeCLI/.build/release/glade --help
```

The examples below assume `GladeCLI/.build/release` is on `PATH`. Diagnostics go
to stderr; transcripts and JSON go to stdout unless `--output` is supplied.
Existing output files are never overwritten. Ctrl-C cancels the active operation.

## Models

```sh
glade models list
glade models download parakeet-v2-fast
glade models status
glade models update parakeet-v2-fast
glade models info parakeet-v2-fast
glade models prepare parakeet-v2-fast
glade models voices kokoro
glade models languages kokoro
glade models download kokoro --languages en-US,ja
glade models delete kokoro --languages ja
glade cache inspect --model parakeet-v2-fast
glade cache clear --model parakeet-v2-fast
glade models delete parakeet-v2-fast
```

Every command accepts `--store /path/to/models` for independent model storage.
Downloads resolve one current Hugging Face `main` snapshot, verify the downloaded
files, and validate the bundle before replacing that model's directory. README
changes alone do not require weight updates. Models with independent language
assets use publisher-owned file groups: a download defaults to one language,
`--languages` adds the requested languages, and updates keep the installed
selection. SwiftModelHub verifies each existing file against HF's checksum
before deciding whether to transfer it. `--model` accepts either a catalog
ID or a complete local bundle directory. Clearing a cache affects only the
selected bundle; inspection reports compiler placement for successful loads,
not hardware utilization.

## Transcription and analysis

```sh
glade asr recording.m4a --model parakeet-v2-fast --json --output words.jsonl
glade asr recording.wav --model parakeet-110-coreml --decoding ctc
glade asr recording.wav --model cohere --word-timings highQuality --aligner mfa
glade live recording.wav --model nemotron-en --realtime --output updates.jsonl
glade align window.wav --model mfa --transcript transcript.txt --language en
glade diarize recording.wav --model diarizer-quality --output speakers.jsonl
glade vad recording.wav --model silero --output activity.jsonl
```

Audio is read and resampled in bounded buffers. Offline transcription uses the
bundle's scheduling and chunk policy; live replay can use real-time pauses or
quality-only catch-up. `live` emits successive JSON updates. `asr --json` emits
ordered segments with offsets and available native/forced word timings. Word
times are relative to the segment; add its start time once.

Standalone `align` accepts a window within the selected aligner's audio capacity.
Offline ASR alignment handles recording segments automatically. Nemotron file
replay supplies native timings and does not accept offline forced alignment or
VAD chunk planning. See `--help` for per-model scheduling, CPU controls, Qwen GPU
decoding, and Core ML strategy/concurrency controls.

## Synthesis

```sh
glade models download pocket
glade tts --model pocket --text 'Welcome to the glade.' --output welcome.wav
glade tts --model kokoro --text-file chapter.txt --voice af_heart --output chapter.wav
glade tts --model kokoro --text-file chapter.txt --voice af_heart \
  --mfa mfa --timings-output chapter-timings.jsonl --output timed-chapter.wav
glade tts --model moss --texts-json passages.json --voice example-reader-a \
  --memory phased --stream --output passages.wav
glade phonemize --model kokoro --text 'A clear voice makes an idea easier to understand.'
```

Glade chooses batching automatically from the work submitted to it.

All synthesis models accept ordinary text. Kokoro and Paradee use Glade's native
Misaki pipeline bundled with each model; Pocket, Ming and MOSS tokenize text internally. Explicit
`--phonemes` remains available for research controls. Text files accept UTF-8 or
UTF-16; JSON input is an ordered array of independent requests. Direct text and
text files are submitted intact as one request, including paragraph breaks and
structured speaker labels. Long requests use the selected model's native planner.
A model with a fixed
utterance budget reports runout instead of presenting truncated speech as complete.

`--stream` writes PCM as it becomes available. File output consumes packets
immediately and has no playback sleeps. `--memory phased` releases supported
weights between generation/codec phases; `overlapped` permits resident overlap.
Actual batching depends on the model's lane capacity and memory budget. `--mfa`
enables English word alignment and MOSS prefix recovery. `--timings-output`
writes timing updates as JSON Lines, including source identity and audio offsets.
The example voice IDs
are listed by `models voices moss`, `models voices moss-local` and
`models voices moss-nano`; their audio, model-specific encoded conditioning,
and license attributions ship as resources. Omit `--voice` and `--voice-file`
for unconditioned MOSS generation.

MOSS `--prefill-size 16` reduces temporary activation size during prompt
processing; the default is 128. This keeps the full prompt and KV context.

For MOSS, a reference audio file can use cached conditioning or an encoder:

```sh
glade voice encode --model /path/to/moss --voice-file voice.wav \
  --voice-encoder /path/to/voice-encoder --output /path/to/conditioning
glade tts --model /path/to/moss --text-file chapter.txt --voice-file voice.wav \
  --voice-codes /path/to/conditioning/moss-normalized-v1-REVISION-FINGERPRINT.json \
  --output chapter.wav
```

The encoder reports its cache directory; pass the generated JSON file to
`--voice-codes`. Reference identity and codec revision are checked before reuse.

Pocket accepts a reference recording directly. Ming also needs the reference's
transcript and encodes the recording once before synthesizing the submitted text:

```sh
glade tts --model /path/to/pocket --voice-file voice.wav \
  --text 'Welcome to the glade.' --output pocket.wav
glade tts --model /path/to/ming --voice-file voice.wav \
  --voice-transcript 'The words spoken in the reference recording.' \
  --text 'Welcome to the glade.' --language en --output ming.wav
```

Ming supports independent task choices: a built-in `--voice`, `--emotion`,
`--dialect`, `--voice-description`, `--instruction`, or the grouped delivery
attributes `--delivery-speed`, `--pitch` and `--volume`. These tasks are mutually
exclusive. Reference audio may accompany an expressive task; a built-in voice
cannot silently override it. `--zero-speaker` inserts the zero speaker slot used
in upstream's instruction examples. `--speaker-embedding` accepts a JSON array
of 192 finite values from a compatible speaker extractor. Neither option is
required for ordinary acoustic voice conditioning. Those two embedding options
apply to the dense 0.5B checkpoint; Tiny runs its native CAMP+ speaker encoder.

The dense Ming checkpoint preserves source numerals and punctuation and streams
completed clause groups in order. Each submitted job retains its random stream
across fragments; independent jobs can share decoder lanes. Its current phased policy
releases executable models between fragments; language, flow and waveform models
remain resident together while a fragment is generated.

Tiny accepts full prose input and internally groups clauses into native
utterances, retaining its original stop rule and generation limit. Capped
utterances retry as smaller pieces; completed pieces stream in source order.
Both Ming models preserve literal text. Tiny uses its own native stop rules and
does not use dense Ming's silence trimming.
Its standard speech task uses a recording and transcript;
without an explicit voice, the CLI selects the included Reader B example.
Emotion, dialect and delivery controls use the recording's speaker identity
without acoustic continuation. Voice design and native IP voices use a masked
speaker slot. Its phased policy releases codec functions during language
generation, then releases language mappings and flow/aggregation functions before
waveform decoding. The language backbone runs on GPU in either policy.

```sh
glade tts --model /path/to/ming-tiny --voice US_James \
  --text 'Welcome to the glade.' --output tiny.wav
glade tts --model /path/to/ming-tiny --voice example-reader-b --language fr \
  --text 'Bienvenue dans la clairière.' --output french.wav
glade tts --model /path/to/ming-tiny --ming-task podcast \
  --voice-references speakers.json --text-file dialogue.txt --output dialogue.wav
```

`speakers.json` is an ordered array of `{"audio":"voice.wav","transcript":"..."}`
objects. Relative audio paths resolve beside that JSON file. The script uses
`speaker_1:`, `speaker_2:`, and subsequent labels in the same order. Podcast and
`--ming-task paralinguistic` do not claim source word timings for their control
labels. Tiny defaults to seed 1234, or 1235 for Podcast; `--seed` overrides it.

## Benchmarks

```sh
glade benchmark asr recording.wav --model parakeet-v2-fast --runs 3 --output asr.json
glade benchmark tts --model moss --texts-json passages.json --voice example-reader-a \
  --batches 1,2,4 --modes complete,streaming --policies overlapped,phased \
  --runs 3 --output tts.json
```

Each configuration warms up before measured passes and saves the median pass
with its matching audio duration and first-audio latency. Preparation is reported
separately. Phased reloads remain inside runtime measurements. Streaming benchmark
demand consumes PCM immediately. Batch comparisons use identical text, voice,
seed, and request count. Use long text that produces enough native chunks, or
`--texts-json` for explicitly independent requests, to exercise larger batches.
MOSS also reports observed peak lane count and its KV allocation
bound, since memory limits can reduce requested concurrency.

Run the library, `GladeTools`, and demo tests sequentially as described in the
[demo validation guide](../GladeDemo/README.md#validation). Routine tests do not
download models or perform inference.
