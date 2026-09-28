# Qwen3 ForcedAligner authoring

Specialized public Core AI implementation of
[`Qwen/Qwen3-ForcedAligner-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf),
source revision `c07281df297b9905d24a508279258cccf987a064`, Apache-2.0.
The independent oracle is Transformers source
`07338b6c74a578868368e6e549dea83414e4b8cb`, loaded from an isolated checkout.
Do not substitute a third-party conversion as the numerical reference.

This is an aligner for supplied words, not another speech recognizer. The
checkpoint has 917,728,896 parameters, including its audio tower, text network,
embedding table and 5,000-class timestamp head. The source name's 0.6B is not
the total parameter count.

## Semantics that must remain intact

- Frontend: 16 kHz PCM, 400-point reflected STFT, periodic Hann, 128 Slaney
  filters, log10 clipping to the utterance peak minus eight, then `(x+4)/4`.
  No preemphasis, dither or per-channel normalization. Pad audio shorter than
  8,000 samples as the source does; right-pad mel frames to multiples of 100.
- The convolutional frontend independently processes each original 100-frame
  window, producing 13 positions. It restarts its sinusoidal positions in each
  window. A single global convolution across window boundaries is incorrect.
- The 24-layer audio Transformer attends in original eight-second windows
  (104 encoded positions), with a shorter final window. Those windows can run
  independently, without removing any source attention context.
- The text input is audio-start, all audio embeddings, audio-end, then each
  BPE-tokenized supplied word followed by two timestamp markers. There are no
  inserted spaces between words and markers and no ASR chat-generation prompt.
- The 28-layer text network uses **causal** attention, grouped query heads,
  per-head Q/K RMS normalization and rotary positions. All input words are
  already known, so the entire sequence executes without autoregressive decoding.
- Only timestamp positions need the final RMS norm and classification head.
  Classes represent 80 ms intervals. Preserve the source's nondecreasing
  subsequence repair, tie breaking, nearest-neighbor snapping and integer-ms
  interpolation; zero-duration words are explicit, not silently widened.

The authoring layout is channels-first with pointwise convolutions and separate
head attention products. RMS normalization is rescaled before squaring to avoid
FP16 overflow: the captured source contains hidden activations above 7,000.
W8A16 text MLPs transfer an exact power of two from gated activations into
projection weights to protect intermediate range. FP32 rewritten versus source,
quantized native versus source, final timestamps, human-boundary error and actual
device placement are separate checks.

## Authoring and qualification

Generated `.aimodel` files, weights, audio, transcript text, reference tensors and
captures belong outside the repository. Use private fixtures with known text;
do not publish recording identities or per-recording results in this repo.

Use the existing Core AI Python environment, with the pinned Transformers checkout
and its isolated dependencies on `PYTHONPATH`. No upstream environment upgrade is
required. `fixture.py` runs the original model and captures frontend/audio/text
boundaries plus final timestamp logits. `export.py --validate-only` checks the
FP32 rewrite before native compilation. Actual output capacity is bounded by both
audio duration and the combined audio/text token count; never truncate to fit.

```sh
python Models/QwenForcedAligner/fixture.py \
  --checkpoint /models/qwen-source --audio /private/input.wav \
  --text /private/transcript.txt --output /private/qwen-reference

python Models/QwenForcedAligner/export.py \
  --checkpoint /models/qwen-source --fixture /private/qwen-reference \
  --output /models/qwen-coreai --precision w8a16 --text-capacities 512 1024 1536 --prefill-capacity 512

swift build -c release --product qwen-aligner-coreai-bench --jobs 2
.build/release/qwen-aligner-coreai-bench --model /models/qwen-coreai \
  --audio /private/input.wav --text /private/transcript.txt \
  --output /private/native.json --capture-dir /private/native-capture --runs 3

python Benchmarks/Alignment/compare_qwen_native.py \
  --fixture /private/qwen-reference --report /private/native.json \
  --capture /private/native-capture --output /private/native-agreement.json
```

Text-length entry points share one weight payload per asset. First specialization,
cached loading and warmed alignment are measured separately. A successful Core AI
load does not by itself establish ANE placement. Keep the source FP32 fixture and
inspect intermediate and per-position errors, since large attention-sink values
can make a sequence-wide RMS result look reassuring while smaller values differ.

Stage-grouping experiments need reference tensors at each new boundary. For
seven-layer groups, capture them with `fixture.py --text-boundaries 7 14 21 28`
and export with `--layers-per-stage 7`. Cached-prefill validation requires more
source positions than the prefill width so that the second block exercises
nonempty history. The exporter checks both requirements before loading weights
or writing assets.

Long-context execution uses a 512-position causal prefill graph with
the original absolute rotary positions and per-layer key/value history. Earlier
positions are retained, not recomputed as unrelated text chunks. A 28-layer
8,192-position configuration needs approximately 840 MiB of FP16 history with
this representation, in addition to weights and other tensors. Specialization
and full-pass memory/performance are qualified separately from the short
parallel path. One four-layer direct 8,192-position graph was stopped after
10.4 minutes of unfinished specialization; the initial bounded prefill graph
specialized in 26.1 seconds and was marked fully ANE by the compiler cache.
A complete long-context runtime trace now matches all 294 graph calls to ANE
predictions, with zero target-process GPU intervals.
An explicit 128-query subdivision of the prefill attention (targeting roughly
2 MiB score tiles) was rejected: it was slower, about 108 ms versus 80 ms per
four-layer graph, and introduced a large native numerical error despite an
accurate FP32 authoring check. Keep this probe option out of release assets.

Batching Q/K normalization across heads traded a small inference cost for lower
specialization time in the full-bundle experiment. With all three dense shapes
and four-layer groups, first observed preparation fell from 13:13 to 8:27;
the full Moon-speech alignment median changed from 7.28 to 7.54 seconds.
All 4,448 raw timestamp classes matched the original native export. Larger
seven-layer groups with the same shapes and normalization were slower to prepare
and run. The selected replacement uses `--batch-qk-norm`; publishing remains on
hold pending the user's instruction. See the
[specialization report](../../Benchmarks/Alignment/qwen-specialization-2026-09-28.md)
for shape tradeoffs, cache caveats, and device qualification.

The initial short-input W8A16 bundle's independent English qualification spans
five clips, 272.7 seconds and 792 supplied words. Three-run warm medians sum to
1.81 seconds (151× real time). Of 1,584 word boundaries, 1,579 match the original
FP16 Transformers result exactly; five differ by 80 ms. Median error against
independent annotations is 23.3 ms for starts and 25.2 ms for ends. A separate
trace matched all 72 graph intervals to ANE predictions, with zero GPU intervals.
See the [aggregate evidence](../../Benchmarks/Alignment/qwen-coreai-2026-09-27.json).
These are supplied-text timing results, not ASR recognition accuracy.

A 238.6-second, 614-word long-context check uses 5,151 valid positions. It runs
at 35× real time with a sampled process footprint of about 2.14 GiB. Of 1,228
raw timestamp classes, 1,221 match the original FP16 source exactly and the
remaining seven differ by one class. Median human-boundary errors are 23.9 ms
for starts and 24.2 ms for ends. This is a longer subset of one short-input
source, not a second independent dataset. Long global attention is materially
slower than the short path. Contiguous initialization and cache copies avoid
unnecessary host scalar loops; neural prefill graphs dominate its runtime.

The current three-dense-shape plus prefill bundle took 792.6 seconds for first
observed sequential preparation, then 0.082 seconds for a fully warmed load.
Earlier related experiments mean OS backend caches were not provably empty.
Weights are shared across all entry points, about 62 MiB per four-layer asset.
The clean release has 38 files totaling approximately 1.11 GB.

`package.py --source BUNDLE --output RELEASE --readme CARD --license LICENSE`
packages only runtime files. Verify uploads against the committed Hugging Face
checksums as described in [the distribution guide](../Distribution/README.md). It excludes private fixtures
and never publishes automatically. The public bundle is
[coder543/qwen3-forced-aligner-coreai](https://huggingface.co/coder543/qwen3-forced-aligner-coreai).

## Swift and CLI interface

`QwenForcedAlignerBundle` validates runtime configuration from `metadata.json`.
`QwenForcedAligner.align(pcm:transcript:language:)` prepares the source's default
word segmentation; `align(pcm:words:language:)` accepts explicit segmentation.
The low-level transcript API requires explicit words for Japanese and Korean,
because the source uses external language-specific tokenizers. The shared
`wordTimings` adapter uses Apple NaturalLanguage segmentation for those languages
and preserves punctuation for display; that segmentation is not claimed to
duplicate the source tokenizers. Do not silently substitute a different
segmenter and claim identical source behavior. Swift accepts ISO language codes;
the bundle's `supported_locales` list records advertised coverage, not an input
restriction.

```sh
sttcoreai --model /models/qwen-coreai --transcript /private/transcript.txt \
  --language en --json /private/input.wav
```

The returned words follow Qwen's alignment units rather than preserving original
punctuation/layout. Applications should retain their original transcript and map
those units explicitly. Timestamps follow the source repair procedure; they are
not made artificially nonzero or clipped to conceal mismatches in supplied text.

The advertised language list describes qualification coverage, not a network
input restriction. `.requested` and `.highQuality` keep native timings outside
that coverage when the recognizer has them; otherwise they attempt Qwen on a
best-effort basis. A small Dutch screening was promising for five of six
sentence spans, with one poor example shared by the source and port. It does
not establish human word-boundary accuracy for Dutch.
