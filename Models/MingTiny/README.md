# Ming 3.0 TTS Tiny

This port follows the released `inclusionAI/Ming-3.0-tts-tiny` checkpoint and its
public task API. The pinned checkpoint/source revisions are recorded in the
metadata templates and numerical references.

The complete runtime distribution is
[`coder543/ming-3.0-tts-tiny-glade`](https://huggingface.co/coder543/ming-3.0-tts-tiny-glade).
It includes the mapped language weights, audio graphs, speaker encoder, tokenizer
and built-in voice catalog. The model card records the qualified Mac pipeline
and its memory requirements; iPhone execution is not qualified.

The checkpoint contains 8,980,997,932 learned parameters: 7,893,389,856 in the
language backbone and 1,087,608,076 in the audio modules. These counts exclude
registered rotary frequencies, expert-routing biases and the inverse-FFT window.
`classify_parameters.py` checks the physical checkpoint names against the
original modules' parameter and buffer registries. The separately distributed
CAMP+ speaker encoder is not included in this checkpoint count.

The native language path uses MLX: 24 layers alternate three Kimi Delta Attention
layers with one multi-latent attention layer. The first feed-forward layer is
dense; the remaining layers select eight of 128 routed experts and add a shared
expert. Routed expert matrices use affine 4-bit weights with groups of 64.
Other learned weights retain their original BF16 values. Recurrent state,
router weights and decay parameters are stored in FP32; operation rounding
is checked separately against the captured source trajectory.
The unused vocabulary head is omitted because speech generation consumes the
backbone's final hidden state.

Audio aggregation and the 16-layer flow network use Core AI. The source
AudioVAE encoder and decoder have identical tensors to the dense Ming model,
so their qualified graphs can be reused after checking the complete tensor
inventory and graph configuration. The CAMP+ speaker network runs in MLX with
the source's full-reference Kaldi filterbank preprocessing.

Tiny has its own tokenizer, task prompts, guidance formula and stopping rule.
It does not use the dense model's text-normalization transducers or fragment
splitter. It supports Chinese, English, German, Spanish, French, Korean and
Japanese. Standard prompted speech requires reference audio and its transcript;
speaker-only controls, named voices, voice design, freeform instructions,
paralinguistic speech and ordered multi-speaker scripts follow their distinct
upstream task contracts.

The default sampler uses ten flow steps, guidance 2, temperature 0, sigma 0.25
and sway -1. Guidance is `unconditional + 2 * (conditional - unconditional)`.
Noise and Euler state are FP32. Velocity, each guidance operation, the scalar
time increment and its velocity product round to BF16 before the FP32 state
addition, matching the original autocast path.
The default old-shift loop emits at least 13 and at most 250 latents, retaining
the terminal latent. Prompt and output positions share the 4096-position
language budget. Glade accepts full prose requests, groups whole clauses into
utterances internally at a soft target of 24 semantic units, preserves paragraph
boundaries with 600 ms pauses, and
folds wrapped-line whitespace before prompt construction. Internal clause splits
do not add an artificial pause.
Glade's controller starts each utterance from the original voice conditioning
and the request's selected seed. The native stop
classifier and 13–250 bounds are unchanged; capped attempts are discarded and
retried as smaller pieces, rather than returned as completed speech. The common
online interface delivers completed utterances in order. Structured Podcast
scripts retain their native turn protocol and separate frame bounds.
Complete waveform output retains upstream silence.
The host waveform reconstruction uses the checkpoint's window, BF16 spectral
head values and trigonometry, and FP32 exponential, complex FFT and overlap-add.

Authoring is split into independently reviewable steps:

- `frontend_reference.py` captures all task prompts and compacts an exact
  tokenizer fixture; `stop_reference.py` verifies the original control flow
  with model-free numerical stand-ins.
- `speaker_reference.py` captures resampling, raw and centered filterbanks,
  and the original CAMP+ output for deterministic signals.
- `generate_reference.py` runs the original model and records its first three
  language steps, KDA/MLA states, router choices, all ten flow calls and random
  draws, stop outputs, complete latents and waveform. Instrumentation makes
  these numerical references unsuitable as performance measurements.
- `projection_reference.py` checks the source autocast boundaries and retains
  exact posterior deviations for the native real-reference comparison.
- `audio_precision_reference.py` isolates BF16/FP16/FP32 component arithmetic
  on saved inputs. `signal_reference.py` generates the small model-free
  spectral reconstruction fixture used by the Swift tests.
- `convert_language.py` packs one expert projection at a time into aligned
  memory-mappable weights; it never loads the full unquantized model.
- `quantized_language_reference.py` reconstructs those exact packed experts in
  the original model, separating quantization error from native-port error.
  Its `--mode speech` control generates the canonical Sunlight passage with
  the same expert values and the upstream sampler to check actual speech.
- `export_audio.py` checks the changed graphs against source FP32 computation
  before exporting them, and emits separate native graph fixtures.

Use a dedicated reference environment. `requirements-reference-gb10.txt`
records the compatible GB10 dependency versions; on that system set
`TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas` to select the CUDA 13 assembler.
All checkpoints, converted bundles and numerical evidence belong on scratch
storage, outside Git. Native trajectory, sampler, reference conditioning and
full-speech qualification are required in addition to component graph checks.
