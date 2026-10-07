# Phonon-2

[Fermion Research's Phonon-2](https://huggingface.co/FermionResearch/Phonon-2)
is a quantization-aware derivative of NVIDIA Parakeet TDT 0.6B V3. It retains
the 24-layer, 1,024-channel FastConformer and two-layer, 640-channel LSTM
predictor with a token-and-duration joint head. Of 627,008,134 parameters,
608,879,616 are in the acoustic encoder. The publisher qualifies English;
the inherited multilingual vocabulary does not establish multilingual quality.

The trained encoder projections have five values per output row:
`{0, -lo, +lo, -hi, +hi}`. `lo` and `hi` are stored FP16 values, not generally
an equally spaced integer grid. The baseline uses 4-bit palettes shared across
two output rows; the faster candidate uses 6-bit palettes shared across eight.
Both use FP16 activations. The exporter checks every compressed weight
byte against its original FP16 value. It does not run another affine INT8
quantization over those weights. Core AI Opt accepts a 3-bit specification,
but Core AI Torch 0.4.2's packing helper lacks 3-bit support. An exact packing
adapter exported a small 3-bit control; its cached plan had no ANE regions.
The size-focused design below instead keeps the original packed encoder records
and supplies reconstructed FP16 weights as ordinary Core AI tensor inputs.

## Experimental distribution

All three variants are published in
[coder543/phonon-2-coreai-experimental](https://huggingface.co/coder543/phonon-2-coreai-experimental)
under CC-BY-4.0. **LUT6 is recommended for speed.** LUT4 offers a smaller
download and lower working memory; the size-focused design reduces the
download further with more load-time work and memory. The latter has Mac
qualification only.

| Variant | Published runtime files | Complete LZRAVEN archive |
| --- | ---: | ---: |
| `lut6/` | 583.4 MB | 283.2 MB |
| `lut4/` | 438.6 MB | 235.0 MB |
| `size/` | 217.2 MB | 178.6 MB |

These are actual packaged sizes, including archive framing. Source-location
metadata was stripped before publication; earlier experiment sizes below
include that metadata and, where stated, measure individual compressed files
rather than complete archives. Every archive was extracted and verified
byte-for-byte. All three final packages reproduced their qualified full-speech
chunk boundaries, tokens, text and timing arrays exactly, with finite
intermediates. Graph signatures and operation counts were preserved.

The [October 7 FluidAudio comparison](../../Benchmarks/FluidAudio/README.md#phonon-2-speed-context-policy-and-compressed-size)
adds a current Core ML baseline, matched-cut controls, memory attribution and
equally compressed bundle sizes. The native LUT6 full-speech result is faster,
while FluidAudio wins the short clip and uses substantially less memory.

This implementation reuses the optimized Parakeet execution layout and TDT
runtime because the architecture is unchanged. The checkpoint loader, weight
storage and qualification are specific to Phonon-2. The palette designs transform
relative position weights into the complete finite Fourier basis, kept in FP16;
the external-weight design retains the original sinusoidal basis. The source container's
INT6 tables expand to FP32 for the reference and round to FP16 where the
accelerator graphs require it. No retraining or pruning is performed.

## Size-focused encoder with external weights

The published experimental bundle is **217.2 MB unpacked**, with a **178.6 MB
AppleArchive download artifact** using lossless LZRAVEN compression. That is
about 9.2% above the publisher's 163.5 MB compressed download. All 264 five-value
encoder records are copied
byte-for-byte from the source checkpoint into a 159.4 MB sidecar. No trained
values are requantized. Swift expands them once into 1.21 GB of FP16 tensor
inputs; every reconstructed tensor is checked against its authoring SHA256.

The six four-layer `.aimodel` encoder graphs contain only 15.5 MB combined.
Their dense projections consume those weight tensors through public Core AI
APIs. They retain the complete 448-position chunk context and the same
publisher pause policy. A single batched decoder asset handles both long files
and one-utterance calls, avoiding the redundant scalar graph. The compact CPU
decoder sidecar remains available for comparison.

On the M3 MacBook Air, three clean runs of the full **“We choose to go to the
Moon”** speech took 5.366, 5.327 and 5.335 seconds: **205.3× real time** at the
median. The 20-second median is 0.365 seconds. This trades some speed and more
working memory for a substantially smaller bundle:

| Core AI design | Raw bundle | Lossless per-file LZRAVEN | Full speech | Full-pass sampled memory |
| --- | ---: | ---: | ---: | ---: |
| External weights | **218.5 MB** | **177.2 MB** | 5.335 s | 2.18 GB |
| LUT4/two-row | 439.8 MB | 232.8 MB | 4.470 s | 0.90 GB |
| LUT6/eight-row | 584.5 MB | 276.5 MB | **2.461 s** | 1.05–1.20 GB |

Memory is sampled client footprint plus simultaneous ANE no-footprint
attribution, excluding unattributed driver/system memory. Download estimates
use identical per-file compression with restored bytes verified. Small metadata
stays plain; container framing and disk I/O are excluded. Zstandard level 3
gives 185.9 MB for the new bundle. Compressed delivery is not integrated into
the app downloader. The authoring bundle's 179.0 MB AppleArchive used bounded
4 MiB blocks and included framing, making it slightly larger than the 177.2 MB
per-file estimate. The published archive above also removes source locations.
Extraction into a fresh directory reproduced every byte of all 35 bundle files.

The new design produces identical token IDs and transcript text to both palette
bundles on the short and full references. Full-speech WER remains 65/2,220,
or **2.93%**, with the same normalized words as the independent FP32 source.
Native timing is not bit-identical: 8 of 2,244 full-speech word intervals and
11 of 4,112 token intervals shift, by at most 160 ms. All are finite, ordered
and within their chunks; this is not a human word-boundary accuracy study.

A complete warmed trace contains **493 ANE predictions and zero target-process
GPU intervals**, including 259 predictions during subsampling/encoding and 234
during decoding. Every encoder stage has ANE activity, and each cached encoder
plan independently reports full ANE placement. Concurrent stage scopes overlap,
so their individual hardware counts must not be added. CPU audio features and
host decoding control remain outside the graphs.

Observed first preparation took **49.7 seconds**, including original-weight
expansion, with unchanged subsampling/decoder specializations reused. Each new
encoder section took about 7.4 seconds. Cached preparation takes 3.56–3.59
seconds, mostly the 3.31-second expansion and integrity checking. The first
preparation log came from a run whose predictions completed but whose benchmark
reporter subsequently rejected the deliberately omitted scalar decoder asset;
that reporting bug was fixed before the clean measurements above. This is not a
repeated clean-install preparation estimate.

The exporter, frozen bundle and numerical checks are preserved separately from
both palette designs. **This new bundle has Mac qualification only**; the phone
measurements below apply to the palette bundles.
See the [size-focused report](../../Benchmarks/Phonon/m3-2026-09-30-size.json).

## Qualified LUT4 baseline

Both experimental palette designs are qualified on the
Mac and iPhone measurements below. The current bundle has one
448-frame encoder shape and six four-layer encoder assets. Splitting the graph
does not split its attention context: every section sees the complete chunk.
The Swift chunker reproduces the publisher's 25–35-second pause search, targeting
30 seconds, with a globally anchored 50 ms RMS grid. All 37 boundaries match
the publisher on the full reference recording; no audio is dropped or overlapped.
The [aggregate baseline report](../../Benchmarks/Phonon/m3-2026-09-30-baseline.json)
records the measurements and their scope.

M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), September 30, 2026. Three-run
medians after preparation and warmup, including features, encoder and decoding.
Audio is JFK's **“We choose to go to the Moon”** speech. The full recording is
18 minutes 15 seconds; the short excerpt is 20 seconds.

| Implementation, publisher pause policy | 20-second excerpt | Full speech | Full RTFx | Full WER |
| --- | ---: | ---: | ---: | ---: |
| Core AI, LUT4/FP16 | 0.330 s | 4.470 s | 245.0× | 2.93% |
| Publisher MLX, default `tdt16,dense16` | 0.231 s | 12.668 s | 86.5× | 3.02% |
| Independent Transformers FP32 source | — | — | — | 2.93% |

Core AI timings exclude file reading and chunk planning. Its full-file planning
adds 0.057 seconds; MLX timing includes its planning. Model loading is excluded
from both. These measurements show a long-file advantage, not a short-file one.
The Core AI full runs were 4.493, 4.470 and 4.466 seconds at nominal thermals.
The publisher runtime is `fermion-research` 0.2.4 with its unmodified defaults.

An independent invocation of the publisher's built-in `fermion speech bench`
CLI confirms the full-file result: 12.452, 12.551 and 12.537 seconds, median
**12.537 seconds (87.4×)**, with loading reported separately at 9.44 seconds.
It uses the same `tdt16,dense16` engine. The first two-file CLI invocation was
variable despite warmup; its raw results and the stable full-file confirmation
are retained in the [CLI report](../../Benchmarks/Phonon/m3-2026-09-30-fermion-cli.json).
The installed `phonon` command is an alias: `phonon transcribe FILE` inserts
`phonon-2` and calls `fermion transcribe phonon-2 FILE` through the same CLI.

The CLI's **3.09 GB peak RSS and 1.76 GB peak MLX** summary does not describe
all retained memory. A dedicated run with public process and Metal counters
measured **11.34 GB peak attributed footprint during the timed API passes**;
the unmodified CLI independently peaked at **12.09 GB** across its load,
warmup and timed pass. Metal allocation size reached **10.53 GB**, including
as much as **9.24 GB of reusable MLX cache**. Active tensors alone still peaked
at 1.76 GB. These GPU allocation counts overlap with the process footprint;
adding them to RSS or footprint would double-count memory.

After the CLI finished, `mx.clear_cache()` reduced its footprint from 11.48 GB
to **2.30 GB**, while its **1.296 GB of active MLX tensors remained unchanged**.
The large default footprint therefore includes reclaimable buffers, not an
inherent 12 GB model requirement. Cache policy was unchanged during every timed
pass; no lower-cache speed claim follows from this cleanup observation. The
memory-instrumented API runs took 12.591, 12.538 and 12.619 seconds, consistent
with the independent speed result. Counters include attributed accelerator
allocations, but not unattributed system/driver memory. Allocation and compressed
ledger values are not a claim that all those bytes were simultaneously resident
in DRAM. See the [memory comparison](../../Benchmarks/Phonon/m3-2026-09-30-memory.json).
Fresh one-pass controls adding graphics no-footprint attribution to the Core AI
sampler measured 2.18 GB for external weights, 0.91 GB for LUT4 and 1.04 GB for
LUT6. All retained their qualified tokens and transcript. These memory controls
do not replace the three-run performance medians above.

WER uses Whisper's English normalizer and 2,220 reference words: Core AI and
FP32 each have 65 errors; MLX has 67. The punctuation-stripping benchmark
normalizer instead gives 5.50%, 5.50% and 5.59%, respectively. This is one
recording, not a general accuracy ranking. Native tokens are repeatable across
runs. Two of 37 chunks differ in tokens from FP32, but the complete normalized
word sequence is identical; the 20-second tokens match FP32 exactly. Scalar and batched Core AI
decoding agree on both recordings. Timings are finite, ordered and within each
chunk; human word-boundary accuracy has not been measured separately.

A warmed full-file hardware trace contains 493 ANE predictions: 259 during the
subsampling/encoder phase and 234 during batched decoding, with zero target-process
GPU intervals. Encoder and batched-decoder compiler metadata also indicate full
ANE placement. CPU features and host TDT control remain outside the graphs.
The scalar FP32 decoder used for independent warmup is a separate comparison
path and has no ANE regions. ANE activity is not a measurement of ALU occupancy.
The untraced full pass peaked around 0.90 GB in the sampled client-plus-ANE
no-footprint ledgers; this excludes unattributed compiler/driver/system memory.

The new encoder/subsampling assets prepared in 179.1 seconds, including about
29.5 seconds per encoder section. Decoder specializations were reused, so this
is not a guaranteed clean-install time for the complete bundle. Subsequent
whole-bundle cached preparation took 0.18–0.66 seconds; host weight expansion
was measured separately (0.12–0.27 seconds).

The first monolithic, per-row-palette encoder did not finish specializing
within 40 minutes 31 seconds and was stopped. Splitting it and sharing palettes
between two rows together produced a usable result; those changes were not
isolated in that full-graph comparison. A 192-frame staged prototype prepared
in 59.4 seconds and transcribed the full speech in 3.05 seconds, but its fixed
15-second cuts raised WER to 9.28% (8.20% even in FP32). It is not the preferred
bundle. Preserving the publisher's chunking matters more than that speed gain.

## Faster LUT6 candidate

Sharing each palette across eight output rows requires 6-bit indices to preserve
all trained values. The complete candidate uses the same six four-layer stages,
448-position shape, chunk boundaries, decoder and scheduling as the baseline.
Its native token IDs, word timings and token timings are identical to the
baseline on both reference recordings. There is no additional quantization of
the weights and no context reduction.

| Implementation | 20-second excerpt | Full speech | Full RTFx |
| --- | ---: | ---: | ---: |
| Saved LUT4/two-row baseline | 0.330 s | 4.470 s | 245.0× |
| LUT6/eight-row candidate | 0.251 s | **2.461 s** | **445.0×** |
| Publisher MLX defaults | 0.231 s | 12.668 s | 86.5× |

The three full-file runs were 2.461, 2.457 and 2.473 seconds at nominal thermals.
This is 45% less inference time than the baseline and about 5.1× the publisher
runtime's throughput on this recording. The WER and source-agreement checks
above remain unchanged. Short-file decoder overhead still limits the benefit.

Observed preparation took 104.2 seconds, reusing the unchanged subsampling and
decoder caches. Five encoder sections each took about 11 seconds; the final
section took 48.3 seconds. Subsequent cached preparation took 0.35 seconds.
Sampled full-file client-plus-ANE memory was 1.05–1.20 GB, compared with about
0.90 GB for the baseline. The raw bundle is 584.5 MB. Lossless LZRAVEN reduces
it to **276.5 MB**, versus 232.8 MB for the baseline: about 19% more potential
download bytes for 45% less inference time. In-memory decoding took 2.23 seconds
with every restored byte verified. Zstandard level 3 instead gives 381.5 MB.
Compressed delivery remains a size experiment, not an implemented downloader
format. The [complete candidate report](../../Benchmarks/Phonon/m3-2026-09-30-group8.json)
records timing, size, preparation, memory and accuracy together.

A separate full-file trace, with intermediate finite-value checks, contains
493 ANE predictions and zero target-process GPU intervals: 259 predictions
during the complete encoder pipeline and 234 during batched decoding. The six
encoder assets' cached compiler metadata also reports full ANE placement.

Use `export_staged.py --group-size 8` with a separate output directory to
reproduce this candidate. Keep `--group-size 2` for the saved baseline. Dense
FP16 was evaluated as a section control; it has not been exported and qualified
as a complete alternative bundle.

## iPhone comparison

iPhone 15 Pro Max (A17 Pro), iOS 27.0.1 (24A446), Release build, September 30,
2026. Three-run medians after warmup, using the same JFK recordings and
distributed runtime settings. These end-to-end timings include bounded WAV
reading, pause planning, features, encoder and decoding; preparation and report
serialization are excluded. All twelve timed runs stayed in the foreground
at nominal thermals, with Low Power Mode disabled.

| Bundle | 20-second excerpt | Full speech | Full RTFx | Full-pass peak memory | Observed first preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact LUT4/two-row | 0.370 s | 5.349 s | 204.8× | 0.90 GB | 243.1 s |
| Faster LUT6/eight-row | 0.321 s | **3.075 s** | **356.2×** | 1.03 GB | 72.6 s |

Every chunk boundary, token ID and transcript matches the corresponding Mac
result, and both bundles agree exactly across all runs. Thus the full-speech
WER remains 2.93% with the normalization above. Separate complete hardware
traces each contain 493 ANE predictions and zero target-process GPU intervals:
259 predictions in subsampling/encoder work and 234 in batched decoding.
Every one of the six encoder sections is accounted for. Cached placement
metadata sometimes returns `unknown` even after successful execution; the
hardware traces establish placement independently.

The LUT6 preparation reused the unchanged decoder and subsampling caches.
The LUT4 preparation included a 0.65-second inactive interval; inference did
not. These are observed first-use times, not repeated clean-install medians.
Cached preparation in the short-clip sessions was 0.40 and 0.36 seconds,
respectively. Memory is the maximum 50 ms sample of app footprint plus its
attributed ANE no-footprint ledger during the full passes, excluding external
or unattributed compiler/driver/system allocations.

LUT6 uses 42% less full-recording time for 19% more bytes in the lossless
LZRAVEN size experiment (276.5 versus 232.8 MB); its raw bundle is 584.5 MB
versus 439.8 MB. Both designs are retained for comparison, with LUT6 preferred
for speed. The distribution table above gives the final published sizes.
The [phone report](../../Benchmarks/Phonon/iphone15pro-2026-09-30.json) records
the individual runs, preparation events, accuracy and hardware evidence.

## Reproduction

Keep checkpoints, generated assets, audio and compiler caches outside Git.
Unpack the pinned upstream archive into `CHECKPOINT`, containing
`model.fermion` and the publisher's NeMo-style `config.json`. Put the NVIDIA
V3 Transformers configuration, processor, generation configuration and tokenizer
JSON files in `CHECKPOINT/base/`; no NVIDIA weight download is needed.

Source revision: `9c7fef3584499a88fe8d394427f45851bbb8b446`.
Tokenizer/configuration revision: `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`.
These record conversion provenance; clients must follow a published bundle's
runtime metadata rather than pinning downloads in application code.

```sh
python Models/Phonon/qualify_reference.py --checkpoint CHECKPOINT \
  --audio JFK20 OTHER_PUBLIC_SAMPLE --output reference-check.json
python Models/Parakeet/export.py --checkpoint CHECKPOINT --audio JFK20 \
  --output BASE --frames 448 --precision lut4a16 --relative-attention fourier \
  --only-stage subsampling
python Models/Parakeet/export_decoder.py --checkpoint CHECKPOINT \
  --output BASE/decoder.aimodel
python Models/Parakeet/export_decoder.py --checkpoint CHECKPOINT \
  --output BASE/decoder_batch.aimodel --batched --batches 16 32 64 128
cp SOURCE/LICENSE-WEIGHTS-CC-BY-4.0.txt BASE/LICENSE
cp SOURCE/NOTICE BASE/NOTICE
python Models/Phonon/export_staged.py --checkpoint CHECKPOINT --base BASE \
  --audio JFK20 --output BUNDLE --layers-per-stage 4 --group-size 2 --publisher-cuts
# Optional separate size-focused export, reusing the qualified common assets:
python Models/Phonon/export_external.py --checkpoint CHECKPOINT --base BUNDLE \
  --audio JFK20 --output SIZE_BUNDLE
swift build -c release --product parakeet-coreai-bench -j 2
.build/release/parakeet-coreai-bench --model BUNDLE --audio AUDIO \
  --output result.json --runs 3 --profile --batch 128 --decoder ane \
  --allow-decoder-rounding --encoder-concurrency 4 \
  --decoder-reuse-outputs --decoder-cache-features --chunk-policy phonon \
  --chunk-seconds 35 --chunks recording.chunks
python Models/Parakeet/validate_recording.py --checkpoint CHECKPOINT \
  --audio AUDIO --chunks recording.chunks --output fp32.json
python Models/Phonon/score.py --native result.json --reference fp32.json \
  --truth TRANSCRIPT --output qualification.json
```

`qualify_reference.py` checks the frontend, masked subsampling, encoder and
greedy search against stock Transformers. Short and long recording checks must
also compare native transcripts to the FP32 source using the same chunk plan.
Palettization exactness alone does not establish FP16 activation accuracy.

The source reference masks every subsampling convolution using valid lengths;
this differs from the original NeMo V3 export. The bundle declares
`subsampling_valid_mask: true`, and the Swift loader rejects a Phonon bundle
that omits it. Native TDT token/word timings use the same validated runtime as
the other offline Parakeet models.

`benchmark_mlx.py` uses the publisher's `fermion-research` runtime without
modifying it. Omit `--chunk-seconds` for its default pause-based segmentation,
or specify the same fixed chunks as Core AI for a controlled comparison.
Report preparation separately from warmed inference, and verify hardware
placement independently of the requested compute preference.

The publisher's own benchmark command can also use the unpacked checkpoint,
without another download:

```sh
fermion speech bench CHECKPOINT --audio JFK_FULL --runs 3 --json
```

## Bundle size experiments

The publisher's 163.5 MB download is a compressed archive; its expanded
container is 177.4 MB. The first four-asset Core AI export was about 526 MB
uncompressed. Of that, 126.2 MB was a host decoder sidecar, including an
83.9 MB embedding-to-LSTM table precomputed from much smaller matrices.
`compact_decoder.py` replaces that sidecar with 13.2 MB of the publisher's
original INT6 codes and scales. The Swift loader reconstructs the same FP32
weights and computes the embedding projection during initialization. Host
initialization is measured separately from model preparation and inference.

The functioning 448-frame, six-stage candidate occupies **439.8 MB** before
outer compression, excluding reference fixtures. Lossless per-file size tests:

| Representation | Complete bundle bytes, decimal MB | In-memory decompression on M3 |
| --- | ---: | ---: |
| Uncompressed `.aimodel` files and compact sidecars | 439.8 | — |
| Zstandard level 3 | 276.1 | 0.40 s |
| Zstandard level 19 | 254.8 | 0.62 s |
| Apple LZFSE | 278.8 | 0.41 s |
| Apple LZRAVEN | **232.8** | 2.10 s |

LZRAVEN is exposed by the public macOS/iOS 27 Compression buffer API. Its
232.8 MB result is about 42% larger than the publisher's 163.5 MB archive,
rather than three times larger. The installed neural assets remain 439.8 MB;
decompression would be a one-time download operation, not an inference cost.
These are individual in-memory codec measurements with byte-for-byte output
verification, excluding disk I/O and container framing. The published archives
require extraction before loading; compressed delivery is not yet integrated
into the app downloader.

Run `measure_compression.py --bundle BUNDLE --output sizes.json` to reproduce
the size tests. `--models-only` excludes probe fixtures and host sidecars;
`--codecs lzraven zstd3` selects a smaller experiment. Keep the functioning
four-layer/two-row-palette design as the baseline for other layout experiments.

`export_palette_probe.py` compares an actual checkpoint FFN matrix in dense
FP16 and lossless grouped-palette representations. Group sizes 1 and 2 use
4-bit indices; groups 4 and 8 require 6 bits to retain all learned values.
Every export checks exact reconstructed weights. These experiments isolate
palette granularity from the full encoder's graph complexity.

Further controls retained the original learned values:

| Experiment | Observed result on M3 |
| --- | --- |
| One-row LUT4, four layers, 448 positions | 33.75 ms; smaller compressed graph but slower than two-row LUT4's 18.85 ms |
| Exact paired-weight LUT6 vectors | Compact export; no ANE regions in the cached small-projection plan |
| Exact three-bit indices | Export succeeds with a packing adapter; no ANE regions in the cached small-projection plan |
| Original sinusoidal relative projections with palette weights | ANE conversion reports an internal error and falls back; 52.0 ms per four-layer section |
| Row-local index assignment within eight-row LUT6 | Same 9.89 ms section time and full ANE plan; 6% smaller section after LZRAVEN; not qualified as a full bundle |
| Packed relative weights followed by a constant transpose | No ANE regions in the small-projection cached plan |
| Original weights as tensor inputs | Full ANE plan; 24.01 ms per four-layer section; qualified as the complete size-focused bundle above |

Reversible bit-plane filters did not materially beat ordinary LZRAVEN on the
best palette control. Small-operator placement comes from compiler metadata;
the complete external-weight bundle additionally has a hardware trace. These
controls explain which designs were retained without implying that all smaller
representations will compile efficiently to the ANE.

The [four-layer storage comparison](../../Benchmarks/Phonon/encoder-storage-2026-09-30.json)
uses identical 35-second audio inputs and a 448-position shape:

| Encoder section storage | Prediction | Observed preparation | Raw section | LZRAVEN section |
| --- | ---: | ---: | ---: | ---: |
| LUT4, two-row palettes (baseline) | 18.85 ms | 30.13 s | 58.8 MB | 33.1 MB |
| Dense FP16 | 12.35 ms | 7.68 s | 202.4 MB | 36.7 MB |
| LUT6, eight-row palettes | 9.89 ms | 10.59 s | 82.9 MB | 40.3 MB |

All three preserve the same FP16 weights and have the same measured native
relative RMS error (0.01038) against the FP32 section. The timing loop checks
every completed prediction, with three warmups and at least five seconds of
measurements. These are section measurements with ANE requested. The full-file
LUT6 qualification is reported above; the original LUT4 baseline remains saved.

## Attribution

Weights are CC-BY-4.0, derived from NVIDIA Parakeet and retrained/quantized by
Fermion Research. `container.py` is the publisher's Apache-2.0 reader with an
attribution header added; its license is included alongside it. Bundles must
retain the upstream weight license and NOTICE and describe conversion changes.
