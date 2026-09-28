# Specialized Parakeet V2/V3 bundles

The short- and long-chunk experiments use **separate exported bundles**. They
share checkpoint loading and model components where the mathematics is the
same. Each quality bundle shares its learned weights across multiple input
shapes. Sources are NVIDIA Parakeet TDT 0.6B V2/V3 at the revisions pinned in
`reference.py`; V3's larger vocabulary is independently qualified.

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
