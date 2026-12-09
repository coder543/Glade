# Underdog Bark 3.0 Plus and Pro

Both checkpoints use the same 24-layer, 1,024-channel FastConformer encoder and
two-layer, 640-channel TDT predictor as Parakeet V3. They descend from Parakeet
Ultra but publish no VAD head. Both support English, including punctuation,
capitalization and verbatim fillers. They are licensed CC-BY-4.0.

Plus ships five- or seven-value palettes for encoder rows (two or three learned
magnitudes, their negatives and zero), ANS-coded
column classes, five-/six-bit integer matrices and FP16 small tensors. Pro ships
BF16 Safetensors. Their upstream downloads are 179.5 MB and 1,254.2 MB. These are
storage differences, not different layer counts or proportionally different
compute requirements. The publisher reports 4.76% and 4.29% average WER across
seven English sets using the Open ASR Leaderboard's scoring code; these are
self-reported results, not an independent Glade evaluation. The frontier figure
compares published weight downloads, rather than matched quantizations of every
competing model. The exact training distinction between the checkpoints is not
documented in their cards.

## Conversion

Use an authoring venv with Transformers 5.19.0, PyTorch 2.9.0, constriction
0.5.0, NumPy 2.4.6, SentencePiece, SoundFile and Core AI Torch 0.4.2. Retain
checkpoints and generated bundles outside Git, in private scratch storage.

```sh
python Models/Bark/download.py --variant plus --output CHECKPOINT
python Models/Bark/export.py --checkpoint CHECKPOINT --output BUNDLE \
  --audio CALIBRATION_16K_MONO_WAV --frames 768
python Models/Distribution/package.py --source BUNDLE --output DISTRIBUTION \
  --preserve-runtime
```

Use `--variant pro` for Pro. The exporter uses Glade's existing Parakeet
frontend, encoder algebra and TDT decoder, with six four-layer encoder assets.
Each attention window keeps its entire finite Fourier basis and full
bidirectional context. Staging does not split the audio or restrict attention.
Plus retains the original encoder row values in exact LUT6 palettes, grouped
over eight source rows. `--palette-rows 2` retains the smaller LUT4 control. Transformed relative
tables, subsampling and the final projection remain FP16. Pro uses FP16 graphs.
No new learned centroids are fitted to the compressed checkpoint.

SiLU uses the equivalent exp/division expression. Convolution masks move before
the bias-free GLU projection: zero projected inputs produce zero GLU output,
preserving the original padded-position semantics. Both rewrites are checked in
FP32 and then qualified with compiled execution, including chunk boundaries.
Pro also expands each depthwise convolution into the original nine shifted
products and a balanced sum. This avoids a native FP16 convolution boundary
error without changing its learned weights, padding or receptive field.

CPU decoder sidecars store Plus's original integer codes/scales or Pro's exact
BF16 matrices. The embedding-to-LSTM lookup table is derived once at load rather
than downloaded. This shares the existing Phonon compact-decoder implementation;
no additional decoder quantization is introduced.

The upstream evaluated frontend prepends 4,000 samples (250 ms) of silence.
Metadata makes this mandatory, reserves shape capacity for it and causes Glade
to pad each independent utterance before feature extraction. Returned word/token
times subtract that padding and clamp to the original recording. Original audio
samples, segment offsets and durations are preserved. Empty input remains empty.

The bundled policy plans contiguous chunks of up to 60 seconds at quiet
boundaries. This bounds memory for long recordings; the publisher also recommends
splitting long inputs to limit memory. It differs from processing an entire
recording in one context. Conversion quality must be compared against the source
on exactly the same cuts, each with its own leading silence. The complete
rewritten FP32 encoder must match the source before native numerical, WER and
placement qualification. Compilation/load time is separate from warm inference.

`container.py` implements the documented wire format independently. Tiny tests
cover class order, odd column counts, signs, FP32 integer-scale products,
compressed side sections and malformed input. The complete Plus reconstruction
has also been compared to the pinned publisher loader on every tensor.

The standard HF tokenizer JSON from the pinned Pro sibling records the skip
flags for unknown/pad/blank tokens. The downloader checks that every one of its
8,192 piece IDs matches Plus's supplied SentencePiece model before using it.
No tokenizer or learned weights are fetched at inference time.

The public Swift entry point is `ParakeetModelBundle(directory:).makeTranscriber()`.
The shared GladeTools/CLI ASR runtime recognizes the same bundle format.
Core AI execution requires physical Apple silicon with iOS 27 or macOS 27.

## Qualification

The [compiler-layout study](../../Benchmarks/Bark/COMPILATION.md) compares
lossless palette layouts and stage boundaries while holding context and source
weights fixed. Whole-model results below describe the qualified distributions.

Check the independent reference against stock Transformers generation before
using it as an accuracy oracle:

```sh
python Models/Bark/qualify_reference.py --checkpoint CHECKPOINT \
  --audio SHORT_16K_MONO_WAV --output STOCK_PARITY_JSON
```

Run `parakeet-coreai-bench` against the stripped distribution, saving the exact
chunk plan with `--chunks`. Feed that plan to
`Models/Parakeet/validate_recording.py`, then score both reports with
`Benchmarks/GraniteTurboCTC/compare.py`. The native benchmark checks independent
versus batched decoding and repeatability. Also compare native token IDs and
valid encoder positions with the FP32 reference, including a nearly full
chunk. Short fixtures alone missed a padding-boundary regression during
development. Use separate uninstrumented runs for throughput and placement
captures for hardware execution; diagnostic file writes affect timing.

### M3 MacBook Air

October 24, 2026, 16 GB RAM, macOS 27.0.1 (26A434). Three warmed runs of the
20-second JFK excerpt and the 1,095.320125-second full speech, with 21 contiguous
quiet-boundary chunks for the full recording:

| Checkpoint | Bundle size | 20-second clip | Full speech | Full RTFx | Whisper-normalized WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plus | 591.1 MB | 0.352 s | 3.937 s | 278.2× | 52/2,220 = 2.34% |
| Pro | 1,329.8 MB | 0.342 s | 4.157 s | 263.5× | 50/2,220 = 2.25% |

Both native conversions match every token ID from their FP32 source on all 21
cuts, and match stock Transformers generation on the short fixture. This is a
limited conversion check, not an independent reproduction of the publisher's
seven-set accuracy claim. Timing includes features, encoder, decoder,
tokenization and native word timing; it excludes file reading, chunk planning,
initialization, specialization and warmup.

Separate Instruments captures observe ANE predictions in every call to each
encoder/subsampling stage and in batched decoding, with no GPU intervals.
Those captures use encoder concurrency one to isolate stage attribution;
the throughput runs use two, with the same graph functions.
First observed `prepare()` times were 103.7 seconds for Plus and 84.5 seconds
for Pro; full-speech cached preparation was 0.113 and 0.131 seconds respectively.
No cache clearing established a clean-device compilation estimate. The source
assets were on network storage. Peak sampled client-plus-separately-attributed
ANE footprint in the full warm runs was 1.32 GB for Plus and 2.11 GB for Pro;
these nonoverlapping task counters do not establish physical residency or all
shared driver allocation.

### iPhone Duo

October 24, 2026, A20 Pro, iOS 27.1 (24A94425). Three-run warm medians using
the Release Glade Benchmark app, foreground throughout at nominal thermal state:

| Checkpoint | Full speech | Full RTFx | Peak sampled client footprint |
| --- | ---: | ---: | ---: |
| Plus | 2.347 s | 466.8× | 1.24 GB |
| Pro | 2.581 s | 424.4× | 1.99 GB |

All tokens, chunk boundaries, consumed sample counts and text match the Mac/source
controls. Phone timing includes bounded WAV reading/conversion and chunk planning
as well as inference; these host stages are excluded from the Mac timings.
Memory is client `phys_footprint`, excluding uncharged accelerator/driver memory.
Separate complete-recording Instruments captures observe ANE predictions in every
encoder/subsampling call and in batched decoding, with no target GPU intervals.
Attribution captures use encoder concurrency one; throughput uses two.
First observed preparation was 195.0 seconds for Plus and 154.4 seconds for Pro,
separate from warm inference. These are observations, not guaranteed clean-cache
compiler times.

Sources: [Plus](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0-Plus),
[Pro](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0-Pro).
