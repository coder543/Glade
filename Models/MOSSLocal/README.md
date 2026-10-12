# MOSS-TTS Local Transformer v1.5

The Swift `GladeMOSS` backend accepts ordinary text through `TTSRequest` and
the shared `TTSSynthesisSession` interface. The global transformer and local
codebook decoder use MLX on GPU. The v2 waveform decoder uses bounded Core AI
graphs, with original FP32 CPU codebooks and stage projections. The recommended
codec splits each projection into shorter channel reductions and sums the
partials in a balanced tree. This reduces ANE precision loss without changing
the original matrices; bundle metadata recommends ANE. Clients can explicitly
select a codec device for experiments without changing the assets.
The [Mac measurement report](../../Benchmarks/MOSSLocal/README.md) records
the numerical controls, hardware placement and GPU comparison.
The [Hugging Face bundle](https://huggingface.co/coder543/moss-tts-local-transformer-v1.5-glade)
contains the language weights, ANE codec and optional reference-audio encoder.

This is a different architecture from MOSS-TTS-v1.5, rather than another
checkpoint for its delayed-codebook decoder. Each 80 ms audio frame takes one
global Qwen3 update followed by twelve sequential codebook predictions through
a one-layer local transformer. Its local attention history resets every frame.
The native v2 codec produces 48 kHz stereo. The earlier MOSS backend produces
24 kHz mono using 32 delayed codebooks and a different codec.

| Model | Text/audio generation | Codec output | Upstream languages |
| --- | --- | --- | ---: |
| [MOSS-TTS-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5) | Qwen3 global transformer, 32 delayed codebooks | 24 kHz mono | 31 |
| [Local Transformer v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) | Smaller Qwen3 global transformer, one local layer, 12 sequential codebooks per frame | 48 kHz stereo | 31 |
| [Nano 100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) | 12-layer 768-wide global transformer, one local layer, 16 sequential codebooks per frame | 48 kHz stereo, dedicated small codec | 20 |

Nano shares the global/local idea, but needs its own tokenizer, transformer
math, generation prefix and codec. It is not supported by this exporter.

## Export

Use isolated Python environments for conversion. `convert.py` requires MLX,
NumPy and safetensors on Apple silicon. `export_codec.py` requires PyTorch,
Core AI Torch and safetensors. Source checkpoints and output bundles belong
outside the repository.

```sh
python Models/MOSSLocal/convert.py --checkpoint LOCAL_SOURCE --output BUNDLE/language
python Models/MOSSLocal/export_codec.py --checkpoint CODEC_V2_SOURCE --output BUNDLE/codec
```

The global matrices use four-bit affine groups of 64. The local layer, audio
embeddings and tied heads retain FP16 weights. Mapped weights avoid eagerly
copying the complete language checkpoint. The codec consists of 23 four-layer
graphs, each with one 16-frame input shape and the upstream causal attention
windows. Stereo samples use frame-major interleaved `[L, R, L, R, ...]` PCM.
`--direct-projections` retains the unsplit GPU precision control; its metadata
recommends GPU because the original direct ANE path has a much larger error.

`reference.py` generates native language/code/waveform fixtures on a larger
host. It explicitly selects FP32 codec computation: merely passing
`dtype=float32` to the upstream loader does not disable its BF16 autocast.
`check_language.py` provides an independent MLX quantization control.
`check_codec.py` compares real upstream codec inputs with the exported graph
math. Qualification must cover generated speech, not just finite tensors.

## Swift and CLI

```swift
import Glade
import GladeMOSS

let backend = try MOSSLocalSynthesizer(
    bundle: MOSSLocalModelBundle(languageDirectory: language, codecDirectory: codec),
    maximumBatchSize: 2)
try await backend.prepare()
let session = TTSSynthesisSession(backend)
let requests = [TTSRequest(.text("Welcome to the glade."))]
let metrics = try await session.offline(requests, execution: .phased()) { chunk in
    // Write or play chunk.audio, respecting its sampleRate and channels.
}
try await backend.unload()
```

```sh
glade tts --model BUNDLE --text "Welcome to the glade." --output speech.wav
glade tts --model BUNDLE --texts-json requests.json --batch-size 2 --output speech.wav
glade tts --model BUNDLE --text-file input.txt --stream --memory phased --output speech.wav
```

Shared offline sessions batch compatible units with a configured lane/KV
budget and retire completed generation lanes. Online sessions currently admit
one lane for incremental codec audio, then finish that unit before waiting for
playback demand. Batched incremental delivery is not implemented. Resident execution keeps both stages loaded but does
not currently overlap their computation. Phased execution releases language
weights for waveform rendering, retaining the sequence's KV state.

The planner preserves native pause markup and IPA spans at cuts. Offline
runouts retry with a new seed and then split the input without returning an
unfinished suffix as completed speech. Online runouts currently report an
error; automatic MFA prefix recovery is not implemented for this backend.

MFA word alignment accepts ordinary text. Inputs containing pause or IPA
controls need an explicit `TTSRequest.spokenText` containing the actual spoken
words and must fit one synthesis unit per request. These requests are validated
before inference; controls are never silently aligned as spoken words.

Voice conditioning uses twelve-codebook references from the v2 codec. Earlier
MOSS reference codes are incompatible. Export its optional FP32 voice encoder
with `Models/MOSS/export_voice_encoder.py`, then use `glade voice encode` or
`MOSSLocalVoiceEncoder`. Encoding runs before the language model is loaded.

The library does not change MLX's process-wide allocator limits. Applications
choose their allocator policy, lane limit, KV budget and stage residency.
