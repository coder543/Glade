# Earlybird 29M

Native Swift streaming support for
[Earlybird](https://huggingface.co/sahilmahendrakar/Earlybird-29M), revision
`b24d6bd6b92ab2a0ef31e438b775662d495c0860`. The source has 29,165,441 parameters:
six encoder and six decoder layers, width 320, eight heads, and 19,007 vocabulary
entries. English only. MIT attribution is retained in `UPSTREAM-LICENSE` and in
the model bundle's `LICENSE` and `NOTICE`.

The optional `GladeEarlybird` product uses MLX Swift on macOS/iOS. Ordinary
Core AI clients do not acquire an MLX dependency. The original packed four-bit
checkpoint remains unchanged on disk; the source's affine values are expanded
to FP32 at load time, including its eight-bit frontend and FP16 small tensors.
An optional Core AI encoder step uses FP16 arithmetic. Its results must be
qualified separately from the FP32 MLX implementation.

## Streaming contract

- Input is continuous mono 16 kHz Float32 PCM, accepted in arbitrary pieces.
  Inference runs at the original 80 ms cadence, with a 240 ms minimum before
  decoding. Causal convolution state, encoder history and cross-attention K/V
  persist across updates.
- Only the encoder's right edge is recomputed. Decoder self-attention is rebuilt
  for the full previous hypothesis on each update; decoding resumes at the first
  changed token. Earlier words may be revised. The learned audio-position table
  is not rolled, extended or truncated.
- One session is one utterance, bounded to 81.86 seconds including allowance for
  the three provisional convolution frames. The API rejects an oversized call
  before consuming it. Call `finish()` and `reset()` between utterances; this
  low-level API does not invent long-recording transcript joins.
- That position-table capacity is not a qualified useful utterance length.
  On the JFK continuous-speech control, both the official streaming and offline
  APIs omit a substantial tail at 60 seconds. The native port agrees. Use short
  utterances with explicit endpointing for a preview integration; do not treat
  this as a complete long-recording transcriber.
- The default `guesses: 0` disables the optional two post-EOS future-word guesses,
  while retaining early recognition of partially spoken words. Greedy sampling,
  the native length budget and the silence-padding scheme are preserved.
- Final incomplete 5 ms input frames are zero-padded so their real samples are
  processed. The upstream wrapper leaves those last sub-frame samples buffered;
  this explicit finalization difference does not change frame-aligned controls.
- Token decoding preserves ID-ordered Unicode spellings and the upstream
  Replace/ByteFallback/Fuse/Strip behavior. No user text tokenizer is needed.

```swift
import Glade
import GladeEarlybird

let bundle = try EarlybirdModelBundle(directory: directory)
let recognizer = try EarlybirdStreamingTranscriber(bundle: bundle)
try await recognizer.prepare()
for pcm in chunks {
  for update in try await recognizer.process(pcm: pcm) {
    // update.text is provisional. Word confidence does not establish timestamps.
    print(update.text)
  }
}
let final = try await recognizer.finish()
try await recognizer.unload()
```

Bundles containing the fused Core AI encoder select it by default. Set
`encoderPolicy: .mlx` to use the FP32 control instead.
The frontend and decoder still use the selected MLX device. Preference is not
proof of accelerator execution; separate hardware traces establish placement.
Startup uses explicit invalid-history masks, including finite dummy queries
that are discarded. All six layers run in one bounded graph call per update.

## Authoring and qualification

Use a Python venv for the authoring tools. `package.py` accepts a pinned original
checkpoint and a fresh output directory. It copies the original weights and
tokenizer and writes the native metadata and ID-ordered vocabulary. It does not
requantize weights or execute downloaded Python code. `export_encoder.py` loads
the pinned MIT unpacker to author the optional bounded Core AI encoder.

`reference.py` is an explicitly invoked upstream CPU control. Both reference and
native benchmarks include a complete warmup, retain each measured pass, and
record all provisional updates. Their timing includes frontend, model work,
word-confidence processing and final flush; preparation and report writing are
separate. Speech excerpts must contain actual speech: the full JFK recording
has a 17-second introduction before the standard 20-second benchmark excerpt.

Run `earlybird-bench --model BUNDLE --audio WAV --output JSON` to measure 5-,
15-, 30- and 60-second prefixes, or supply `--seconds`. The optional `--snapshot`
writes diagnostic encoder states and teacher-forced decoder logits after timing.
The benchmark refuses to overwrite an existing report. Models and generated
fixtures belong outside the checkout.

The benchmark accepts `--encoder mlx|ane`, `--mode earlybird|earlybird-quality|nemotron-quality|nemotron-dual`
and `--quality-model` for comparison. `--mlx-cache-mib` explicitly sets the
standalone harness's shared MLX buffer-pool budget; the library itself does not
change global memory policy. Reports separate post-run active/cached MLX bytes
from process footprint samples.

See the [Mac qualification](../../Benchmarks/Earlybird/README.md) for measured
throughput, traced placement, numerical parity and the long-window limitation.
