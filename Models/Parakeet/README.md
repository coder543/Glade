# Specialized Parakeet V2/V3 and Ultra bundles

The short- and long-chunk experiments use **separate exported bundles**. They
share checkpoint loading and model components where the mathematics is the
same. Each quality bundle shares its learned weights across multiple input
shapes. Sources are NVIDIA Parakeet TDT 0.6B V2/V3 at the revisions pinned in
`reference.py`; V3's larger vocabulary is independently qualified.

## Parakeet Ultra

Ultra uses its own strict safetensors loader and tokenizer adapter. Every
published encoder, predictor and joint parameter is loaded from Moondream's
post-trained checkpoint; no V3 weights are substituted. Its stride-only
subsampling masks differ from the NVIDIA reference and are preserved in both
authoring and Swift. The 8,193-way TDT vocabulary and duration decisions are
qualified independently before native tests.

The model's small convolutional speech head runs on CPU over the existing ANE
subsampling output. It analyzes globally normalized, bounded 120-second blocks
and selects the last suitable pause before a 30-second cap. Subsampling tiles
include an aligned halo. Every audio sample is retained, including silence.
The bundle carries this policy and its head weights; apps do not derive cuts
from the model's display name. `qualify_ultra_vad.py` compares native head
probabilities against FP32, and `qualify_ultra_languages.py` checks public
multilingual samples and native timing bounds.

On the M3 Moon speech, fixed 15-second cuts scored 3.92% Whisper-normalized WER;
the learned cuts scored 2.43%, matching the source error counts under each
frozen plan. The learned transcription pass took 2.48 seconds, plus 0.32 seconds
of VAD analysis. Preparation is separate. These are conversion checks on one
recording, not a general comparison of model quality. Ultra's model license is
CC-BY-4.0 and its distribution remains separate from NVIDIA V3.

The sanitized native-VAD bundle passed full-recording qualification on iPhone
15 Pro Max: 3.447-second median including file reads/VAD, 1.14 GB peak footprint,
65.88-second initial preparation and identical Mac tokens/boundaries in all
three runs. A complete Instruments-owned launch captured 278 ANE prediction
intervals and zero app GPU intervals. The 20-second phone median was 0.218 s.
The distribution's [model card](../Distribution/parakeet-ultra-card.md) records
measurement scope, cache caveats and source accuracy.

## Short chunks

The measured 15-second configuration uses a 192-position encoder, the complete
finite Fourier relative-position table, concurrent scalar encoder calls, and
batched decoding over independent chunks. See the
[benchmark record](../../Benchmarks/Parakeet/README.md) for the exact options.
Published bundles carry their chunking and decoder choices in `runtime.json`.
The ordinary library and CLI read those settings instead of deriving them from
the fast/quality label. Input shapes come from `metadata.json`; changing the
bundle's shapes does not require changing the app.

```sh
python Models/Parakeet/export.py --checkpoint CHECKPOINT --audio AUDIO \
  --output SHORT_BUNDLE --frames 192 --relative-attention fourier
```

## Long chunks

The current quality candidate uses 45-second and four-minute shapes: 576 and
3,008 padded encoder positions. Four minutes contain 3,000 valid positions.
The original 1,024-coordinate sinusoidal basis is preferable to blindly
expanding the short-window Fourier basis with the long context. All original
frequencies, all keys and all 24 encoder layers remain present.

The initial long export and the exact tiled-subsampling candidate are separate
directories so fallback, performance and numerical changes can be compared:

```sh
python Models/Parakeet/export.py --checkpoint CHECKPOINT --audio AUDIO \
  --output LONG_CONTROL --frames 576 3008 --only-stage encoder \
  --relative-attention sinusoidal --split-glu --accurate-silu
python Models/Parakeet/export_long_subsampling.py --checkpoint CHECKPOINT \
  --audio AUDIO --base LONG_CONTROL --output LONG_ANE --tile-frames 192
python Models/Distribution/package.py --source LONG_ANE --output QUALITY_BUNDLE \
  --profile quality --chunk-seconds 240
```

`long_context.py` tiles only the finite-receptive-field subsampling convolutions.
Each interior tile has an eight-mel-frame halo on either side; the three
stride-two kernel-three convolutions have a 15-frame receptive field. Original
padding and intermediate masks are preserved. Features are normalized over
the entire audio chunk before tiling, and the encoder receives the complete
assembled sequence. This does not create independent short attention contexts.

For checkpoints on a network volume, `--in-memory-checkpoint` in the exporter,
tiled subsampler exporter, and recording validator reads
the weights into RAM instead of repeatedly faulting memory-mapped pages from
the share during validation and quantization. This trades resident memory for
authoring time without changing weights or adding a local checkpoint copy.

The quality encoder uses `x / (1 + exp(-x))` for SiLU. On the V2 native fixture,
this mathematically equivalent expression reduced projected encoder relative
RMS error from 13.6% to 2.04%. Both 576- and 3,008-position functions produce
identical valid outputs on that fixture. Always check native activations against
the independent FP32 source; a readable transcript alone missed this problem.

`export_long_context_probe.py` checks one full-context block against the
independent source before a large export. `validate_recording.py` evaluates
the FP32 source on the exact frozen chunk boundaries for WER comparison.

The requested replacement uses a short shape for clips up to 45 seconds and
four-minute chunks for longer audio. It remains a separate download from fast.
The previous five-minute and one-/three-/five-minute experiments are retained
as comparison results. Measurements and the short/long tradeoff are in the
[long-context record](../../Benchmarks/Parakeet/LONG_CONTEXT.md).

## Native timing

Both decoder placements retain emission frames and the duration predicted for
that emission. Token start/end times use the model's 80 ms frame step, with zero
durations preserved. Word timing joins SentencePiece subwords and attaches
standalone punctuation to the preceding token end. Library/CLI segment timings
are relative to the chunk start; add the segment offset once in a client app.
These are native decoder alignments, not forced alignment.

## AoT experiments

`--split-glu` uses separate value/gate projections instead of slicing one wide
projection. It preserves output-row quantization groups. This variant compiled
to offline ANE code in both a four-block control and the complete encoder where
the original graph failed. Complete-recording AoT/source tokens match, but the
variant differs slightly from the existing short-bundle transcript; it remains
an explicit experiment rather than a new default.

Use the public `Benchmarks/compile_aot.py` driver to retain compiler diagnostics,
hashes, sizes and placement flags. A successful compiler exit is insufficient.
Swift bundles accept explicitly supplied `encoder.aimodelc`,
`subsampling.aimodelc`, `decoder.aimodelc` and `decoder_batch.aimodelc` names as
alternatives to source assets. Compiled assets take precedence if both exist;
Core AI validates device compatibility when loading. Use a separate benchmark
bundle to compare source versus compiled assets without replacing either.
See the [AoT experiments](../../Benchmarks/AOT.md) for compiler results and
the distinction between offline compilation and device-side preparation.
