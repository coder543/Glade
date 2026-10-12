# MOSS-TTS Nano 100M

`MOSSNanoSynthesizer` accepts ordinary text through Glade's direct synthesis API
and shared online/offline `TTSSynthesisSession`. Its global and local language
transformers and causal waveform decoder use Core AI, preferring ANE. The
original SentencePiece BPE tokenizer, compiled normalization map, tied
embeddings and sampling rules are implemented in Swift. The trained language
weights cover the upstream model's 20 languages in one bundle.

The global transformer has twelve 768-wide GPT layers. For each 80 ms audio
frame, a one-layer local transformer predicts the text continuation/EOS control
and sixteen sequential audio codebooks. Local attention resets every frame.
The dedicated small audio codec produces interleaved 48 kHz stereo PCM. Its
four transformer stages retain the original causal windows and layer counts.
Original FP32 codebooks and boundary projections run on CPU. There are two
language assets and four codec assets.

Sampling follows the actual recommended CLI resolver at upstream revision
`8b7bcc9341b3b4ef3a3a58ba1338a7d85ff133eb`: text temperature 1, audio temperature
0.8, audio top-p 0.95, top-k 25, audio repetition penalty 1.2, sampling enabled.
These settings live in the model metadata. The Swift and PyTorch random-number
generators differ; a seed reproduces the Swift run but does not promise identical
sampled audio across runtimes.

## Export and native controls

Use an isolated environment with PyTorch, Transformers 4.57, SentencePiece,
safetensors and Core AI Torch. Download the original sources outside this repo:

- `OpenMOSS-Team/MOSS-TTS-Nano-100M` at
  `44502f80dbf9743528fa921cc544d662c685ebec`.
- `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` at
  `6aa02b01e445cc585582cf0ba480bc3ea6c8dd68`.

```sh
python Models/MOSSNano/export.py --checkpoint NANO_SOURCE --codec CODEC_SOURCE --output BUNDLE
python Models/MOSSNano/reference.py --checkpoint NANO_SOURCE --codec CODEC_SOURCE \
  --reference-audio reference.wav --output FIXTURE
python Models/MOSSNano/reference.py --checkpoint NANO_SOURCE --codec CODEC_SOURCE \
  --tokenizer-only --output FIXTURE
swift build -c release --product moss-nano-bench
.build/release/moss-nano-bench --model BUNDLE --fixture FIXTURE --output RESULTS --device ane
.build/release/moss-nano-bench --model BUNDLE \
  --tokens-fixture FIXTURE/tokenizer-fixture.json --output RESULTS
```

The numerical controls compare the original FP32 implementation with the last
global hidden state, all seventeen teacher-forced cached local positions, and
the entire codec waveform. The global LayerNorm uses a smaller algebraically
equivalent rescaling to avoid FP16 variance overflow on GPU. Matrix reductions
are split into 256-channel partials and summed in a balanced tree; matrices and
biases retain their original values. No further weight quantization is applied.

The export provides a 64-position prefill and one-position decode with a
1,024-position cache. Text is planned into units of at most 75 SentencePiece
tokens; each unit has a 375-frame/30-second generation ceiling. Oversized
references and generation runouts report errors rather than silently truncating
input or treating unfinished audio as a completed result. Long input preserves
all source characters across ordered units, each with its own generation context.

## Swift and CLI

```swift
import Glade

let backend = try MOSSNanoSynthesizer(bundle: MOSSNanoModelBundle(directory: bundleURL))
try await backend.prepare()
let session = TTSSynthesisSession(backend)
let request = TTSRequest(.text("Welcome to the glade."))
let metrics = try await session.offline([request]) { chunk in
    // Persist or play chunk.audio in source order.
}
try await backend.unload()
```

Online sessions emit causal codec packets containing up to 1.28 seconds of
audio, followed by the shorter final packet. They finish the admitted unit before
waiting for playback demand. One generation lane is supported. Phased execution
releases Core AI functions between completed units; it does not switch phases
inside a unit. CPU embeddings and codec boundary tables remain available while
the backend exists. Language is detected by the model from text; `request.language`
is a hint for optional word alignment rather than a forced generation language.

```sh
glade tts --model BUNDLE --text 'Welcome to the glade.' --output speech.wav
glade tts --model BUNDLE --text-file chapter.txt --stream --output chapter.wav
```

For reference-audio conditioning, the optional `GladeMOSS` product provides
`MOSSNanoVoiceEncoder`. Encoding resamples to 48 kHz, duplicates mono into stereo,
and retains the original loudness. References are limited to 80 ms–20 seconds.
No transcript is required. Encoded references can be cached using the audio's
fingerprint and matching codec revision.

```sh
python Models/MOSS/export_voice_encoder.py --checkpoint CODEC_SOURCE \
  --source-revision 6aa02b01e445cc585582cf0ba480bc3ea6c8dd68 --output VOICE_ENCODER
glade voice encode --model BUNDLE --voice-file reference.wav \
  --voice-encoder VOICE_ENCODER --output VOICE_CACHE
glade tts --model BUNDLE --text 'Welcome to the glade.' --voice-file reference.wav \
  --voice-encoder VOICE_ENCODER --output cloned.wav
```

`reference.py --voice-only` records original encoder latents and reference codes.
The benchmark's `--voice-encoder VOICE_ENCODER` control compares those with the
Swift encoder and quantizer. Models, fixtures, generated audio and traces stay
outside Git. Source licensing is retained in `UPSTREAM-LICENSE`; the Swift BPE
port's SentencePiece/Darts notices are under `Notices`.

## Follow-up experiments

- Separate neural hardware time from host dispatch, tensor construction and
  cache copying in the per-call traces. The sequential local decoder makes
  17 calls per frame, or 212.5 calls per second of generated audio.
- Test a complete local-frame graph that includes embeddings, tied heads and
  sampling. It must preserve EOS, repetition history, top-k ties, the nucleus
  cutoff and original numerical behavior. Verify that indexing/sampling stays
  on the intended device before assuming fewer host calls will help.
- Compare a CPU local decoder with ANE/GPU and evaluate real batching of
  independent utterances. Measure latency, throughput, memory and energy before
  changing defaults; model size alone does not establish the best device.
