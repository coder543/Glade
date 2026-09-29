# Pending model uploads

No queued uploads remain as of September 29, 2026. The user authorized publication
of the qualified dual-mode Nemotron English bundle after the earlier hold.

The subsequently published checksum-manifest cleanup removed root and profile
`SHA256.json` files from all ten Core AI repositories and updated their model
cards. Runtime assets were unchanged. The original publication commits below
record provenance; clients now verify against Hugging Face snapshot metadata.
All updated cards were checked against their new uploaded commits.

## Published

- Nemotron English: shared-weight 160 ms preview and 1.12 s quality entrypoints,
  qualified on M3 and iPhone 15 Pro Max. Updated current-bundle performance,
  preparation, placement and accuracy documentation. Published at
  [a8c91d5](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-coreai/commit/a8c91d5fc16d70f4590f4ae7946dae410a680323).
  All 17 payload/card files verified against Hub checksums. Local evaluation
  receipts, authoring qualification JSON and quad-shape experiments were excluded.

- Qwen3 ForcedAligner: selected W8A16 export with batched Q/K normalization,
  four layers per text asset, dense shapes 512/1024/1536, 512-position prefill and
  8192-position context. Published qualified runtime assets, metadata, checksums,
  and updated Mac/iPhone performance and preparation measurements in
  [c3c0435](https://huggingface.co/coder543/qwen3-forced-aligner-coreai/commit/c3c0435cdb68b7fbc36cf77d35e64b4e63230691).
  Failed AoT fallback artifacts were excluded.
- Parakeet V3: model card now includes the measured Apple Core AI implementation
  comparison, methodology, accuracy limits and runtime feature differences.
  Updated README checksum in
  [d887e5d](https://huggingface.co/coder543/parakeet-v3-coreai/commit/d887e5d6af18faab5126d603a4dcaf4b8b49a1a2).
  Runtime weights were unchanged.

Qualification details remain in the
[ForcedAligner experiment report](../Benchmarks/Alignment/qwen-specialization-2026-09-28.md).
