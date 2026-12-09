# Model publication log

Historical record of published bundles and cleared upload queues. Despite
the filename, there are currently no pending uploads.

## October 20, 2026 publications

- [Pocket TTS](https://huggingface.co/coder543/pocket-tts-glade/commit/fb6cbbd6a21c6de27e9a63d82a69bbbdd7b4599a):
  six new English small variants (18.2M, 6.9M and 1.9M; base/REFL), plus a
  coherent schema-3 update to the seven-language original. All 384 payload/card
  files match HF's native hashes; the generated attributes file is also verified.
  The catalog uses the original root and `small/…` prefixes.
- [Ming 3.0 TTS 0.5B](https://huggingface.co/coder543/ming-3.0-tts-0.5b-glade/commit/ae99c6ec77cebe3af4f6e5cfef5afb5f5bcc4931):
  45 files, 2,010.2 MB, all HF-native identities verified.
- [Ming 3.0 TTS Tiny](https://huggingface.co/coder543/ming-3.0-tts-tiny-glade/commit/98f824cf61f3255cd27a2ca869e31f8f84578944):
  40 files, 6,907.3 MB, all HF-native identities verified. Mac-qualified; no
  phone qualification claim. Both Ming conversions and Pocket are in Glade TTS.

The [Ming receipt](Distribution/publication-ming-2026-10-20.json) preserves
revisions, exact bytes and staging identities. Verification did not redownload
or rerun model weights. Redundant publication copies were removed after checks;
qualified sources and useful measurement evidence remain in private scratch storage.

[Paradee v1.1 and v1.0](https://huggingface.co/coder543/paradee-8m-glade/commit/ad4eae429708ab02854e4aeee526f71a32186867)
are published at the root and `v1.0/`. Both use full 510-phoneme context and
upstream sentence-first planning; no compact profile is offered. All 56 payload
files and server attributes match HF-native hashes. The single snapshot replaces
only the obsolete root vocoder, retaining the V1.0 vocoder inside its profile.
See the [receipt](Distribution/publication-paradee-2026-10-20.json) and
[qualification](../Benchmarks/Paradee/v1.1.md): 90.5× and 54.3× on complete JFK,
with matched 748.75-second outputs and coherent full-text coverage.
There are no pending uploads from this model-porting work.

## Glade publication — October 8, 2026

All 14 speech/audio repositories use `-glade` identifiers. Old API and download
URLs redirect, with source revisions unchanged by the rename. The ASR collection
is [Glade ASR](https://huggingface.co/collections/coder543/glade-asr-6ab9c1c4380cbd8c03fd58f0).
ASR model cards describe Glade integration; runtime weights were unchanged.

[Glade TTS](https://huggingface.co/collections/coder543/glade-tts-6ac8595f3da87be66fa135aa)
contains four published, Mac-qualified conversions:

- [Kokoro-82M](https://huggingface.co/coder543/kokoro-82m-glade): native
  510-phoneme context, 20 payload/card files verified against HF hashes.
- [Paradee-8M](https://huggingface.co/coder543/paradee-8m-glade): mixed
  INT8/FP16 profile, 18 payload/card files verified.
- [Pocket TTS](https://huggingface.co/coder543/pocket-tts-glade): W8 language,
  FP16 Mimi, alba voice, 17 payload/card files verified.
- [MOSS-TTS-v1.5](https://huggingface.co/coder543/moss-tts-v1.5-glade): mapped
  GPU language weights, ANE codec, optional FP32 voice encoder; all 131
  payload/card files verified. No private reference voice/audio was uploaded.

Core AI packaging strips source locations while checking unchanged graph
signatures and operation statistics. Cards include the measured runtime,
preparation scope and numerical limits, with `base_model_relation: quantized`.
No separate checksum inventories or compiled device caches are distributed.
There are no pending uploads for these four TTS models.

Parakeet TDT–CTC 110M is published with 15-second Fast and 120-second Quality
Core AI profiles, both offering native TDT/CTC decoding and word timings, plus
one portable 15-second Core ML source bundle. Both Core AI profiles are
Mac/iPhone-qualified; Core ML is qualified on Mac, iPhone and Apple Watch Ultra 4.
There are no pending 110M uploads. See the [exporter](Parakeet110M/README.md)
and [publication receipt](../Benchmarks/Parakeet110M/publication-2026-10-01.json).

The September 30 publications are listed below. Qwen3-ASR and Parakeet Ultra each have one variant and no
Fast/Quality app suffix. Phonon-2 is a separate experimental distribution with
three storage designs.

The 12 published cards with upstream model links now explicitly declare
`base_model_relation: quantized`. These README-only updates identify the
quantized/reduced-precision conversions correctly in the Hub's model tree.
Each uploaded README hash and resulting `base_model:quantized:` tag was
verified. Silero has no Hub base-model relationship and was unchanged.

Qwen's experimental four-minute/five-lane shared-block runtime has Mac
full-recording token parity and traced ANE placement at context 4,096, with
110.17-second inference and 5.42 GB peak combined memory. The larger-cache
transition and iPhone quality qualification remain deferred. These experimental
quality assets are not part of the published bundle.

The earlier queue was cleared on September 29, 2026. The user authorized
publication of the qualified dual-mode Nemotron English bundle after the hold.

The subsequently published checksum-manifest cleanup removed root and profile
`SHA256.json` files from all ten Core AI repositories and updated their model
cards. Runtime assets were unchanged. The original publication commits below
record provenance; clients now verify against Hugging Face snapshot metadata.
All updated cards were checked against their new uploaded commits.

## Published

- Parakeet TDT–CTC 110M: Fast (144.7 MB), Quality (149.7 MB), and portable
  Core ML (141.3 MB), licensed CC-BY-4.0. Both Core AI packages preserve their
  qualified Mac tokens after compiler source-location metadata stripping.
  Quality phone qualification is stable across three passes in each mode,
  with complete ANE tracing and no app GPU intervals. Published at
  [8daffb5](https://huggingface.co/coder543/parakeet-tdt-ctc-110m-glade/commit/8daffb505da4116bcb517dfb1adddcca49660a60).
  File verification uses the Hub's recorded hashes; no checksum manifest is
  distributed. See the [publication checks](../Benchmarks/Parakeet110M/publication-2026-10-01.json).

- Phonon-2: experimental LUT6, LUT4 and size-focused external-weight bundles,
  with lossless AppleArchive downloads. LUT6 is recommended for speed; LUT6
  and LUT4 are Mac/iPhone-qualified, while the size-focused design has Mac
  qualification only. Source locations were stripped with graph summaries
  unchanged. The final packages reproduced every full-speech chunk boundary,
  token, transcript and timing value from their qualified source variants;
  every archive extracted byte-for-byte. Published at
  [57106e7](https://huggingface.co/coder543/phonon-2-glade-experimental/commit/57106e71fab76e7aae8e39ad883a9087e9a00d5f).
  All 114 repository files were verified against Hub hashes, including its
  generated `.gitattributes`, and the repository was added to Glade ASR.
  See the [publication checks](../Benchmarks/Phonon/publication-2026-09-30.json).
- Parakeet Ultra: native VAD, up-to-30-second chunks and batched ANE decoding.
  Full phone token/boundary parity, 3.447-second median, 65.88-second initial
  preparation; complete trace with 278 ANE intervals and no app GPU intervals.
  Published at [9ddf123](https://huggingface.co/coder543/parakeet-ultra-glade/commit/9ddf123d4fc05f81901e53252fb6d5119d79b6dc).
  All 25 repository files verified against Hub hashes, including its generated
  `.gitattributes` file.
- Qwen3-ASR 1.7B: the phone-qualified 30-second/eight-lane compact-cache runtime,
  with an additional final-package Mac regression preserving every token.
  Published at [2cca592](https://huggingface.co/coder543/qwen3-asr-1.7b-glade/commit/2cca59264acf1f2ae6395bbfd63e9973d7bb390b).
  All 31 repository files verified against Hub hashes. Both repositories were
  added to the Glade ASR collection without changing its description.

- Nemotron English: shared-weight 160 ms preview and 1.12 s quality entrypoints,
  qualified on M3 and iPhone 15 Pro Max. Updated current-bundle performance,
  preparation, placement and accuracy documentation. Published at
  [a8c91d5](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-glade/commit/a8c91d5fc16d70f4590f4ae7946dae410a680323).
  All 17 payload/card files verified against Hub checksums. Local evaluation
  receipts, authoring qualification JSON and quad-shape experiments were excluded.

- Qwen3 ForcedAligner: selected W8A16 export with batched Q/K normalization,
  four layers per text asset, dense shapes 512/1024/1536, 512-position prefill and
  8192-position context. Published qualified runtime assets, metadata, checksums,
  and updated Mac/iPhone performance and preparation measurements in
  [c3c0435](https://huggingface.co/coder543/qwen3-forced-aligner-glade/commit/c3c0435cdb68b7fbc36cf77d35e64b4e63230691).
  Failed AoT fallback artifacts were excluded.
- Parakeet V3: model card now includes the measured Apple Core AI implementation
  comparison, methodology, accuracy limits and runtime feature differences.
  Updated README checksum in
  [d887e5d](https://huggingface.co/coder543/parakeet-v3-glade/commit/d887e5d6af18faab5126d603a4dcaf4b8b49a1a2).
  Runtime weights were unchanged.

Qualification details remain in the
[ForcedAligner experiment report](../Benchmarks/Alignment/qwen-specialization-2026-09-28.md).
