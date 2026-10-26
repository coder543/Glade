# Ming 3.0 TTS 0.5B

This exporter preserves the dense Qwen2.5 backbone, continuous audio aggregator,
classifier-free-guided flow sampler, and 44.1 kHz VAE from
[`inclusionAI/Ming-3.0-tts`](https://github.com/inclusionAI/Ming-3.0-tts).
The source and checkpoint revisions live in `reference.py`; the upstream MIT
license is retained in `UPSTREAM-LICENSE`.

The complete runtime distribution is
[`coder543/ming-3.0-tts-0.5b-glade`](https://huggingface.co/coder543/ming-3.0-tts-0.5b-glade).
It includes the tokenizer, normalization transducers, built-in voice catalog and
reference encoder. The model card records the selected representation and
qualified Mac performance.

The checkpoint has 494,032,768 language-backbone parameters and 985,418,508
auxiliary parameters: 1,479,451,276 in total. The auxiliary count includes the
reference encoder, waveform decoder, audio aggregator, flow sampler and small
projection heads. Exported metadata records the complete component inventory;
registered rotary-frequency and inverse-FFT window buffers are excluded.

The Swift runtime consumes ordinary text and the checkpoint tokenizer. It
preserves numerals, punctuation and inline controls instead of expanding numbers
or running the Chinese/English normalization transducers. Prose is grouped at
clause boundaries around a target of 24 semantic units; a complete long clause
can exceed that target. Blank lines retain paragraph pauses, and wrapped lines
become spaces in the spoken prompt. Context limits trigger smaller source slices;
capped generations are discarded and retried without extending native stop limits.
Built-in voices are named instruction controls. Acoustic voice references
require the corresponding transcript.

Online delivery returns each completed fragment in source order,
using the upstream whole-fragment waveform reconstruction. The same native
pipeline serves direct synthesis and offline requests.

## Swift interface

`MingTTSSynthesizer` implements the common `TTSSynthesizing` interface, including
ordinary text requests, language selection, reproducible seeds and ordered
online/offline sessions. Glade automatically batches active fragments from
independent submitted jobs using the bundle's supported capacities. Callers do not
choose a lane count. Each lane keeps its own prompt, KV history, seed and stop
decision; completed lanes are removed. Language decoding, flow sampling and
audio aggregation share work, while prefill and waveform reconstruction retain
their original per-utterance behavior. The bundle contains the tokenizer and text frontend;
applications do not need Python or pre-tokenized input.

Each fragment starts a fresh generation with the original voice conditioning;
generated KV caches and latent history do not carry between fragments. Its
random stream continues from the previous fragment, including draws spent on
capped attempts. Glade therefore batches independent submitted jobs, with one
active fragment per job, and preserves the fragment dependency within each job.
Later jobs' completed audio spools to temporary files when source-order delivery
is requested, so the first job can stream without retaining all later PCM in RAM.

`MingTTSTask` selects ordinary speech, a built-in voice, emotion, delivery
attributes, Sichuanese or Cantonese, voice design, or a free-form instruction.
These are separate upstream tasks: a built-in voice cannot silently replace
an emotion or instruction request. Built-in Chinese and English voice IDs come
from the pinned upstream cookbook. Japanese, Korean, German, French and Spanish
can use acoustic reference conditioning.

For a reference voice, call `encodeVoice(_:transcript:seed:)` with the audio and
its matching transcript, then reuse the returned `MingTTSVoiceConditioning`.
`setVoiceConditioning(_:)` changes or clears that conditioning between requests.
An optional `MingTTSSpeakerConditioning` is independent of the acoustic
reference: it accepts an existing 192-dimensional speaker embedding or the
upstream all-zero projected speaker slot. Ordinary acoustic cloning does not
require a speaker embedding extractor. Unconditioned built-in voices, voice
design and free-form instructions automatically use the cookbook's zero speaker
slot. An explicit zero slot cannot be combined with an acoustic reference.

GladeDemo offers the built-in voices and its four existing LibriSpeech/Kokoro
examples. Its Options disclosure exposes the task controls. GladeCLI also
accepts reference audio with a matching transcript.

## Conversion

Use an isolated Python environment for the pinned upstream requirements and
the Core AI conversion environment for `export.py`. Checkpoints, exports,
waveforms and reference fixtures belong outside Git, on the scratch volume.

```sh
python reference.py \
  --checkpoint "$CHECKPOINT" --source "$UPSTREAM_SOURCE" --output "$FIXTURES"

python export.py \
  --checkpoint "$CHECKPOINT" --source "$UPSTREAM_SOURCE" --output "$BUNDLE"

python qualification_fixtures.py \
  --checkpoint "$CHECKPOINT" --source "$UPSTREAM_SOURCE" --bundle "$BUNDLE"
```

The default candidate uses FP16 projection weights for the language backbone
and INT8 projection weights with FP16 activations for the flow sampler, audio
aggregator, reference encoder and waveform decoder. Embeddings retain the
checkpoint values in FP16, and the small CPU projection tables use FP32.
Metadata records the language precision separately from the other graph
families. Quantization and placement still require waveform qualification;
component parity alone does not establish synthesis quality.

Flow projections remain unsplit. Other graph families split projection
reductions into 256-channel groups. `--language-precision`,
`--language-normalization` and `--flow-reduction-channels` retain explicit
controls for numerical and placement experiments; setting the flow reduction
width to `0` selects the unsplit graph.

Language and codec graphs use explicit KV buffers. The language context is
512 positions, including prompt text and acoustic conditioning. Codec
attention uses the trained 64-position causal window. The codec's linear
upsampling and 3,528-point inverse FFT are performed outside the graph, with
the original 882-sample hop, periodic Hann window and 1,323-sample edge trim.
Splitting the transformer into groups does not change its attention context.
The language residual stream uses a bundle-declared scale of `1/8` to represent
activations that exceed FP16's range. The scale is folded into attention output
and feed-forward down projections before weight conversion. Language
normalization rescales each row before computing FP16 statistics, bounding
squared values and retaining a representable epsilon for near-zero rows. It
uses the correspondingly scaled epsilon; the final normalized output and
attention KV caches retain their original scale.

The ten flow steps use the upstream EPSS schedule, sway coefficient `-1`,
guidance `conditional + 2 * (conditional - unconditional)`, sigma `0.25`,
and temperature `0`. Initial Gaussian noise remains stochastic at temperature
zero; the upstream sampler also consumes its SDE-noise draws at that setting.
Glade preserves that draw order and the initial reference-posterior draw count.
Its reproducible Gaussian generator is not bit-identical to CUDA's generator.
The stop head is accepted after at least five generated latent frames.

## Qualification fixtures

`frontend_reference.py` generates upstream prompt IDs, a compact tokenizer
fixture, normalization cases and text-splitting cases. `--with-fst` also runs
the upstream Pynini normalizers.

`reference.py` compares the channel-first graphs with the original PyTorch
modules, including GQA, rotary layout and cached attention.
`qualification_fixtures.py` writes full-asset expectations, ten-step flow
integration expectations and an inverse-FFT waveform fixture.
`generate_reference.py` retains a complete upstream synthesis, its continuous
latents, and the first three steps' conditioning and random inputs. Its
synchronous fixture collection is for correctness, not throughput measurement.
`voice_reference.py` retains prepared reference PCM, the original acoustic
encoder's posterior and its exact random draw for native voice-encoder checks.

`prompt_diagnostics.py` captures a real prompt at every upstream language layer,
creates padded native graph fixtures, and compares FP32, FP16 and actual W8
quantizer simulations. Language residual scaling, normalization precision and
per-head attention remain separately selectable controls in the exporter.

`qualification-cases.json` records short texts from the pinned upstream cookbook
covering all seven languages. The reference-recording fields identify the
upstream acoustic example; its audio remains outside this repository.
